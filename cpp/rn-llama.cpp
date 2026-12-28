#include "rn-llama.h"
#include "rn-gpu-policy.h"
#if defined(GGML_USE_HEXAGON)
#include "ggml-hexagon.h"
#endif
#include "ggml-cpu.h"
#include "rn-tts.h"
#include "rn-mtmd.hpp"
#include "rn-completion.h"
#include "rn-slot-manager.h"
#include "rn-common.hpp"

// Include multimodal support
#include "tools/mtmd/mtmd.h"
#include "tools/mtmd/mtmd-helper.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#if !defined(_MSC_VER)
#include <cxxabi.h>
#endif
#include <cstring>
#include <fstream>
#include <mutex>
#include <typeinfo>

#if defined(__ANDROID__)
#include <android/set_abort_message.h>
#endif

namespace rnllama {

std::string current_exception_message() {
    try {
        throw;
    } catch (const std::exception & e) {
        return e.what();
    } catch (...) {
#if defined(_MSC_VER)
        // MSVC / clang-cl: no Itanium C++ ABI (<cxxabi.h>) to query the type.
        return "Unknown error";
#else
        // Objective-C exceptions land here too; their type name is the class name.
        const std::type_info * type = abi::__cxa_current_exception_type();
        if (type == nullptr) {
            return "Unknown error";
        }
        int status = 0;
        char * demangled = abi::__cxa_demangle(type->name(), nullptr, nullptr, &status);
        std::string name = (status == 0 && demangled != nullptr) ? demangled : type->name();
        std::free(demangled);
        return "Unknown error (exception type: " + name + ")";
#endif
    }
}

namespace {

void populate_lora_metadata(common_adapter_lora_info &la) {
    if (la.ptr == nullptr) {
        la.task_name.clear();
        la.prompt_prefix.clear();
        return;
    }

    char buf[1024];
    llama_adapter_meta_val_str(la.ptr, "adapter.lora.task_name", buf, sizeof(buf));
    la.task_name = buf;
    llama_adapter_meta_val_str(la.ptr, "adapter.lora.prompt_prefix", buf, sizeof(buf));
    la.prompt_prefix = buf;
}

void clear_init_lora_ownership(common_init_result_ptr &llama_init) {
    if (llama_init != nullptr) {
        // common_init_from_params() owns adapters loaded during init. Once runtime
        // adapter state changes, those original handles should be released too.
        llama_init->lora().clear();
    }
}

bool has_speculative_type(const common_params_speculative &speculative, common_speculative_type type) {
    return std::find(speculative.types.begin(), speculative.types.end(), type) != speculative.types.end();
}

} // namespace

bool speculative_uses_draft_context(const common_params_speculative & speculative) {
    return speculative.draft.n_max > 0 &&
        std::any_of(speculative.types.begin(), speculative.types.end(), [](common_speculative_type type) {
            switch (type) {
                case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
                case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
                case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
                case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
                case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                    return true;
                default:
                    return false;
            }
        });
}

bool speculative_enabled(const common_params_speculative & speculative) {
    return common_speculative_n_max(&speculative) > 0;
}

int32_t speculative_draft_limit(const llama_rn_context & rn, const common_speculative * spec) {
    const int32_t n_max = common_speculative_n_max(spec);
    if (llama_model_is_recurrent(rn.model) || llama_model_is_hybrid(rn.model)) {
        return std::min<int32_t>(n_max, (int32_t) llama_n_rs_seq(rn.ctx));
    }
    return n_max;
}

void check_speculative_rollback(const llama_rn_context & rn, const common_params_speculative & speculative) {
    const bool uses_draft = speculative_uses_draft_context(speculative);
    const bool target_rs  = llama_model_is_recurrent(rn.model) || llama_model_is_hybrid(rn.model);
    if (target_rs && llama_n_rs_seq(rn.ctx) < (uint32_t) (uses_draft ? speculative.draft.n_max : 1)) {
        throw std::runtime_error(
            "speculative decoding on a recurrent or hybrid model needs a draft head (MTP, EAGLE-3 or "
            "DFlash) or n-gram, enabled when loading the model");
    }
    // A standalone draft model keeps its own KV cache, which recurrent/hybrid memory cannot roll back.
    if (has_speculative_type(speculative, COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE)) {
        const llama_model * model_dft = rn.getMTPDraftModel();
        if (target_rs || llama_model_is_recurrent(model_dft) || llama_model_is_hybrid(model_dft)) {
            throw std::runtime_error("draft-simple does not support recurrent or hybrid models yet");
        }
    }
}

size_t backend_dev_count() {
    return ggml_backend_dev_count();
}

ggml_backend_dev_t backend_dev_get(size_t index) {
    return ggml_backend_dev_get(index);
}

const char * backend_dev_name(ggml_backend_dev_t dev) {
    return dev ? ggml_backend_dev_name(dev) : nullptr;
}

enum ggml_backend_dev_type backend_dev_type(ggml_backend_dev_t dev) {
    return ggml_backend_dev_type(dev);
}

const char * backend_dev_reg_name(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? ggml_backend_reg_name(reg) : nullptr;
}

std::string backend_dev_device_id(ggml_backend_dev_t dev) {
    if (!dev) {
        return "";
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    return props.device_id ? props.device_id : "";
}

ggml_backend_buffer_type_t backend_cpu_buffer_type() {
    return ggml_backend_cpu_buffer_type();
}

bool read_gguf_file_info(const std::string & path, gguf_file_info & info,
                         const std::vector<std::string> & skip) {
    struct gguf_init_params params = {
        /*.no_alloc = */ false,
        /*.ctx      = */ NULL,
    };
    struct gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (!ctx) {
        return false;
    }
    info.version = gguf_get_version(ctx);
    info.alignment = gguf_get_alignment(ctx);
    info.data_offset = gguf_get_data_offset(ctx);
    const int n_kv = gguf_get_n_kv(ctx);
    info.kv.clear();
    info.kv.reserve(n_kv);
    info.arr_lengths.clear();
    for (int i = 0; i < n_kv; ++i) {
        const char * key = gguf_get_key(ctx, i);
        // gguf_kv_to_str flattens a whole array into one string, with no length
        // bound by default. For a tokenizer that is megabytes of std::string
        // built here and dropped by the caller, which only ever wanted to know
        // how many entries there were. Record the count and skip the text.
        if (std::find(skip.begin(), skip.end(), key) != skip.end()) {
            if (gguf_get_kv_type(ctx, i) == GGUF_TYPE_ARRAY) {
                info.arr_lengths.emplace_back(key, gguf_get_arr_n(ctx, i));
            }
            continue;
        }
        info.kv.emplace_back(key, gguf_kv_to_str(ctx, i));
    }
    gguf_free(ctx);
    return true;
}

json get_backend_devices_info() {
    return backend_devices_info();
}

// ggml only prints its fatal assertion message to stderr, which logcat does not capture, so an
// Android crash report would carry just a SIGABRT backtrace. Forward the message to the platform
// log (and to the tombstone) before the process aborts.
static void ggml_abort_log_callback(const char *message) {
    log("ERROR", "ggml_abort", 0, "%s", message);
#if defined(__ANDROID__)
    android_set_abort_message(message);
#else
    fprintf(stderr, "%s\n", message);
#endif
}

void install_ggml_abort_handler() {
    ggml_set_abort_callback(ggml_abort_log_callback);
}

static const std::vector<ggml_type> kv_cache_types = {
    GGML_TYPE_F32,
    GGML_TYPE_F16,
    GGML_TYPE_BF16,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_IQ4_NL,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q5_1,
};

ggml_type kv_cache_type_from_str(const std::string & s) {
    if (s.empty()) {
        return GGML_TYPE_F16; // Default to F16 if empty string
    }

    for (const auto & type : kv_cache_types) {
        if (ggml_type_name(type) == s) {
            return type;
        }
    }

    // Return default type instead of throwing to avoid crashes
    return GGML_TYPE_F16;
}

enum llama_flash_attn_type flash_attn_type_from_str(const std::string & s) {
    if (s == "on") {
        return LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    if (s == "off") {
        return LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    return LLAMA_FLASH_ATTN_TYPE_AUTO;
}


void log(const char *level, const char *function, int line,
                       const char *format, ...)
{
    va_list args;
    #if defined(__ANDROID__)
        char prefix[256];
        snprintf(prefix, sizeof(prefix), "%s:%d %s", function, line, format);

        va_start(args, format);
        android_LogPriority priority;
        if (strcmp(level, "ERROR") == 0) {
            priority = ANDROID_LOG_ERROR;
        } else if (strcmp(level, "WARNING") == 0) {
            priority = ANDROID_LOG_WARN;
        } else if (strcmp(level, "INFO") == 0) {
            priority = ANDROID_LOG_INFO;
        } else {
            priority = ANDROID_LOG_DEBUG;
        }
        __android_log_vprint(priority, "RNLlama", prefix, args);
        va_end(args);
    #else
        printf("[%s] %s:%d ", level, function, line);
        va_start(args, format);
        vprintf(format, args);
        va_end(args);
        printf("\n");
    #endif
}

std::string token_piece_to_output_string(const std::string & piece)
{
    std::string out = piece;
    // if the size is 1 and first bit is 1, meaning it's a partial character
    //   (size > 1 meaning it's already a known token)
    if (out.size() == 1 && (out[0] & 0x80) == 0x80)
    {
        std::stringstream ss;
        ss << std::hex << (out[0] & 0xff);
        std::string res(ss.str());
        out = "byte: \\x" + res;
    }
    else if (!utf8_is_well_formed(out))
    {
        out = utf8_sanitize(out);
    }
    return out;
}

// format incomplete utf-8 multibyte character for output
std::string tokens_to_output_formatted_string(const llama_context *ctx, const llama_token token)
{
    return token_piece_to_output_string(token == -1 ? "" : common_token_to_piece(ctx, token));
}

std::string tokens_to_str(llama_context *ctx, const std::vector<llama_token>::const_iterator begin, const std::vector<llama_token>::const_iterator end)
{
    std::string ret;
    for (auto it = begin; it != end; ++it)
    {
        ret += common_token_to_piece(ctx, *it);
    }
    return ret;
}

bool model_uses_mrope(const llama_model *model) {
    if (model == nullptr) {
        return false;
    }
    const enum llama_rope_type rope = llama_model_rope_type(model);
    return rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE;
}

static std::string state_meta_path(const std::string &state_path) {
    return state_path + ".meta";
}

void write_state_meta(const std::string &state_path, const std::vector<std::string> &bitmap_hashes) {
    const std::string meta_path = state_meta_path(state_path);
    if (bitmap_hashes.empty()) {
        std::remove(meta_path.c_str());
        return;
    }
    // Write-through-temp + rename so an interrupted write can never leave a
    // stale sidecar describing a different state file
    const std::string tmp_path = meta_path + ".tmp";
    {
        std::ofstream out(tmp_path, std::ios::trunc);
        if (!out.is_open()) {
            LOG_WARNING("Failed to write state metadata: %s", tmp_path.c_str());
            std::remove(meta_path.c_str()); // fail closed: no metadata beats wrong metadata
            return;
        }
        out << "rnllama-state-meta v1\n" << bitmap_hashes.size() << "\n";
        for (const auto &hash : bitmap_hashes) {
            out << hash << "\n";
        }
        out.flush();
        if (!out.good()) {
            LOG_WARNING("Failed to write state metadata: %s", tmp_path.c_str());
            out.close();
            std::remove(tmp_path.c_str());
            std::remove(meta_path.c_str());
            return;
        }
    }
    if (std::rename(tmp_path.c_str(), meta_path.c_str()) != 0) {
        LOG_WARNING("Failed to replace state metadata: %s", meta_path.c_str());
        std::remove(tmp_path.c_str());
        std::remove(meta_path.c_str());
    }
}

static std::string state_ckpt_path(const std::string &state_path) {
    return state_path + ".ckpt";
}

// Not appended to the session file as upstream's server does (#26004): the
// whole-context llama_state_load_file the app uses rejects trailing bytes.
// 8-byte magic, the last two characters the format version.
static const char RN_CKPT_MAGIC[8] = {'R','N','C','K','P','T','0','3'};
static const size_t RN_CKPT_MAX = 1;   // the newest (longest) snapshot only (~19 MiB for Qwen3.5 0.8B at 4k tokens)

static uint64_t fnv1a(uint64_t h, const void *data, size_t n) {
    const auto *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

// Model id: its description, parameter count, size and layer/embedding shape.
static uint64_t ckpt_model_id(const llama_model *model) {
    uint64_t h = 1469598103934665603ull;
    if (model == nullptr) return h;
    char desc[256] = {};
    llama_model_desc(model, desc, sizeof(desc));
    const uint64_t shape[4] = { llama_model_n_params(model), llama_model_size(model),
                                (uint64_t) llama_model_n_layer(model), (uint64_t) llama_model_n_embd(model) };
    h = fnv1a(h, desc, strlen(desc));
    return fnv1a(h, shape, sizeof(shape));
}

static uint64_t ckpt_tokens_hash(const std::vector<llama_token> &tokens) {
    const uint64_t n = tokens.size();
    uint64_t h = fnv1a(1469598103934665603ull, &n, sizeof(n));
    return fnv1a(h, tokens.data(), tokens.size() * sizeof(llama_token));
}

// The sidecar body is upstream llama.cpp's slot-file checkpoint appendix
// (server-context.cpp, "server : preserve context checkpoints across slot
// save/restore", #26004 / 033df86b6), byte for byte: SCKP magic, version 1,
// count, then per checkpoint n_tokens, pos_min, pos_max and the target, draft
// and spec blobs (draft and spec empty here). A later move to per-sequence
// slot files can append this same body after the state. The helpers below are
// copied verbatim from there (server-internal, not exported).
static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
static constexpr uint32_t SLOT_CKPT_VERSION = 1;

static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
    if (!ifs.read((char *) dst, size)) {
        return false;
    }
    n_read += size;
    return true;
}

template <typename Buf>
static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
    uint64_t n = 0;
    // check the size against the bytes left in the file before allocating, the size field may be corrupted
    if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
        return false;
    }
    buf.resize(n);
    return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
}

static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
    ofs.write((const char *) src, size);
    n_written += size;
}

template <typename Buf>
static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
    const uint64_t n = buf.size();
    ckpt_write(ofs, &n, sizeof(n), n_written);
    if (n > 0) {
        ckpt_write(ofs, buf.data(), n, n_written);
    }
}

void write_state_checkpoints(const std::string &state_path, const llama_model *model,
                             const std::vector<llama_token> &saved, const std::vector<rn_state_checkpoint> &checkpoints) {
    const std::string path = state_ckpt_path(state_path);
    std::remove(path.c_str());
    // The newest snapshots that lie within the saved tokens.
    std::vector<const rn_state_checkpoint *> keep;
    for (const auto &ck : checkpoints) {
        if (ck.n_tokens() > 0 && ck.n_tokens() <= saved.size() && !ck.data.empty() &&
            std::equal(ck.tokens.begin(), ck.tokens.end(), saved.begin())) {
            keep.push_back(&ck);
        }
    }
    std::sort(keep.begin(), keep.end(), [](auto *x, auto *y) { return x->n_tokens() > y->n_tokens(); });
    if (keep.size() > RN_CKPT_MAX) keep.resize(RN_CKPT_MAX);
    if (keep.empty()) {
        return;
    }
    const std::string tmp_path = path + ".tmp";
    bool ok;
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ok = ofs.is_open();
        if (ok) {
            size_t n_written = 0;
            // Our header: which model, and exactly which saved token list.
            const uint64_t model_id = ckpt_model_id(model), tokens_hash = ckpt_tokens_hash(saved);
            ckpt_write(ofs, RN_CKPT_MAGIC, sizeof(RN_CKPT_MAGIC), n_written);
            ckpt_write(ofs, &model_id, sizeof(model_id), n_written);
            ckpt_write(ofs, &tokens_hash, sizeof(tokens_hash), n_written);
            // Upstream's appendix body.
            const uint32_t magic   = SLOT_CKPT_MAGIC;
            const uint32_t version = SLOT_CKPT_VERSION;
            const uint32_t count   = (uint32_t) keep.size();
            ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
            ckpt_write(ofs, &version, sizeof(version), n_written);
            ckpt_write(ofs, &count,   sizeof(count),   n_written);
            const std::vector<uint8_t> none;
            for (const auto *ck : keep) {
                const int64_t   n_tokens = (int64_t) ck->n_tokens();
                const llama_pos pos_min  = 0;                              // memory holds [0, n_tokens)
                const llama_pos pos_max  = (llama_pos) ck->n_tokens() - 1;
                ckpt_write(ofs, &n_tokens, sizeof(n_tokens), n_written);
                ckpt_write(ofs, &pos_min,  sizeof(pos_min),  n_written);
                ckpt_write(ofs, &pos_max,  sizeof(pos_max),  n_written);
                ckpt_write_buf(ofs, ck->data, n_written);                  // data_tgt
                ckpt_write_buf(ofs, none, n_written);                      // data_dft
                ckpt_write_buf(ofs, none, n_written);                      // data_spec
            }
            ofs.flush();
            ok = ofs.good();
        }
    }
    // Fail closed: no snapshots beats wrong snapshots (the chat then reads again).
    if (!ok || std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        LOG_WARNING("Failed to write state checkpoints: %s", path.c_str());
        std::remove(tmp_path.c_str());
        std::remove(path.c_str());
    }
}

std::vector<rn_state_checkpoint> read_state_checkpoints(const std::string &state_path, const llama_model *model,
                                                        const std::vector<llama_token> &loaded) {
    std::vector<rn_state_checkpoint> kept;
    std::ifstream ifs(state_ckpt_path(state_path), std::ios::binary | std::ios::ate);
    if (!ifs.is_open() || loaded.empty()) {
        return kept;
    }
    const size_t n_avail = (size_t) ifs.tellg();
    ifs.seekg(0);
    size_t n_read = 0;
    char hdr_magic[sizeof(RN_CKPT_MAGIC)] = {};
    uint64_t model_id = 0, tokens_hash = 0;
    uint32_t magic = 0, version = 0, count = 0;
    if (!ckpt_read(ifs, hdr_magic, sizeof(hdr_magic), n_read) || std::memcmp(hdr_magic, RN_CKPT_MAGIC, sizeof(hdr_magic)) != 0 ||
        !ckpt_read(ifs, &model_id, sizeof(model_id), n_read) || !ckpt_read(ifs, &tokens_hash, sizeof(tokens_hash), n_read) ||
        !ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC ||
        !ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
        !ckpt_read(ifs, &count, sizeof(count), n_read) || count > RN_CKPT_MAX) {
        LOG_WARNING("state checkpoints for %s: unreadable or another format, ignored", state_path.c_str());
        return kept;
    }
    if (model_id != ckpt_model_id(model)) {
        LOG_WARNING("state checkpoints for %s: saved with another model, ignored", state_path.c_str());
        return kept;
    }
    if (tokens_hash != ckpt_tokens_hash(loaded)) {
        LOG_WARNING("state checkpoints for %s: from another save of the chat, ignored", state_path.c_str());
        return kept;
    }
    for (uint32_t i = 0; i < count; ++i) {
        int64_t n_tokens = 0;
        llama_pos pos_min = 0, pos_max = 0;
        std::vector<uint8_t> data_tgt, data_dft, data_spec;
        if (!ckpt_read(ifs, &n_tokens, sizeof(n_tokens), n_read) ||
            !ckpt_read(ifs, &pos_min,  sizeof(pos_min),  n_read) ||
            !ckpt_read(ifs, &pos_max,  sizeof(pos_max),  n_read) ||
            !ckpt_read_buf(ifs, data_tgt,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            LOG_WARNING("state checkpoints for %s: truncated, ignored", state_path.c_str());
            return {};
        }
        // a saved checkpoint always holds a target state (as upstream)
        if (data_tgt.empty() || n_tokens <= 0 || (size_t) n_tokens > loaded.size()) {
            LOG_WARNING("state checkpoints for %s: invalid, ignored", state_path.c_str());
            return {};
        }
        rn_state_checkpoint ck;
        ck.tokens.assign(loaded.begin(), loaded.begin() + n_tokens);   // the header hash proves loaded == saved
        ck.data = std::move(data_tgt);
        kept.push_back(std::move(ck));
    }
    return kept;
}

std::vector<std::string> read_state_meta(const std::string &state_path) {
    std::vector<std::string> hashes;
    std::ifstream in(state_meta_path(state_path));
    if (!in.is_open()) {
        return hashes;
    }
    std::string line;
    if (!std::getline(in, line) || line != "rnllama-state-meta v1") {
        return hashes;
    }
    size_t count = 0;
    if (!std::getline(in, line)) {
        return hashes;
    }
    try {
        count = std::stoul(line);
    } catch (const std::exception &) {
        return hashes;
    }
    for (size_t i = 0; i < count && std::getline(in, line); i++) {
        hashes.push_back(line);
    }
    if (hashes.size() != count) {
        hashes.clear(); // truncated sidecar - treat as absent
    }
    return hashes;
}

// Well-formed UTF-8 lead bytes and the range of their first continuation
// byte (Unicode 15.0, table 3-7). The restricted first-continuation ranges
// exclude overlong encodings, UTF-16 surrogates and values > U+10FFFF.
// Returns the sequence length, or 0 for anything that cannot start a
// multi-byte sequence (ASCII, continuation bytes, invalid leads).
static size_t utf8_lead_info(unsigned char c, unsigned char & lo, unsigned char & hi)
{
    lo = 0x80; hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) { return 2; }
    if (c == 0xE0)              { lo = 0xA0; return 3; }
    if (c >= 0xE1 && c <= 0xEC) { return 3; }
    if (c == 0xED)              { hi = 0x9F; return 3; }
    if (c >= 0xEE && c <= 0xEF) { return 3; }
    if (c == 0xF0)              { lo = 0x90; return 4; }
    if (c >= 0xF1 && c <= 0xF3) { return 4; }
    if (c == 0xF4)              { hi = 0x8F; return 4; }
    return 0;
}

size_t utf8_incomplete_suffix_length(const std::string & text)
{
    const size_t n = text.size();

    // the lead of an incomplete sequence can be at most 3 bytes from the end
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        const unsigned char c = text[n - back];
        if ((c & 0xC0) == 0x80) {
            continue;
        }
        unsigned char lo, hi;
        const size_t seq_len = utf8_lead_info(c, lo, hi);
        if (seq_len == 0 || back >= seq_len) {
            return 0; // not a lead, or the sequence is already complete/dead
        }
        // the continuations seen so far must be in range for this lead
        for (size_t k = 1; k < back; ++k) {
            const unsigned char cc = text[n - back + k];
            if (cc < (k == 1 ? lo : 0x80) || cc > (k == 1 ? hi : 0xBF)) {
                return 0;
            }
        }
        return back;
    }

    return 0; // lone continuation bytes at the end are dead, not incomplete
}

bool utf8_is_well_formed(const std::string & text)
{
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = text[i];
        if (c < 0x80) {
            i++;
            continue;
        }
        unsigned char lo, hi;
        const size_t seq_len = utf8_lead_info(c, lo, hi);
        if (seq_len == 0 || i + seq_len > n) {
            return false;
        }
        for (size_t k = 1; k < seq_len; ++k) {
            const unsigned char cc = text[i + k];
            if (cc < (k == 1 ? lo : 0x80) || cc > (k == 1 ? hi : 0xBF)) {
                return false;
            }
        }
        i += seq_len;
    }
    return true;
}

std::string utf8_sanitize(const std::string & text)
{
    std::string out;
    out.reserve(text.size());

    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = text[i];
        if (c < 0x80) {
            out += (char) c;
            i++;
            continue;
        }

        unsigned char lo, hi;
        const size_t seq_len = utf8_lead_info(c, lo, hi);
        // seq_len == 0: stray continuation byte or invalid lead (0xC0/0xC1/0xF5..0xFF)

        if (seq_len == 0) {
            out += "\xEF\xBF\xBD"; // U+FFFD replacement character
            i++;
            continue;
        }

        // consume the maximal valid subpart of the sequence
        size_t k = 1;
        while (k < seq_len && i + k < n) {
            const unsigned char cc = text[i + k];
            if (cc < (k == 1 ? lo : 0x80) || cc > (k == 1 ? hi : 0xBF)) {
                break;
            }
            k++;
        }

        if (k == seq_len) {
            out.append(text, i, seq_len);
        } else {
            out += "\xEF\xBF\xBD";
        }
        i += k;
    }

    return out;
}

std::string utf8_stream_gate::feed(const std::string & piece)
{
    pending += piece;

    const size_t hold = utf8_incomplete_suffix_length(pending);
    const size_t ready_len = pending.size() - hold;
    std::string ready = utf8_sanitize(pending.substr(0, ready_len));
    pending.erase(0, ready_len);
    return ready;
}

std::string utf8_stream_gate::finish()
{
    if (pending.empty()) {
        return {};
    }
    std::string tail = utf8_sanitize(pending);
    pending.clear();
    return tail;
}

std::string generated_token_index::append(std::string & text, utf8_stream_gate & gate, const std::string & piece, llama_token token)
{
    const std::string emitted = gate.feed(piece);

    // The text is cut where a stop word begins: forget the tokens past its end
    while (!starts.empty() && starts.back().first >= text.size()) {
        starts.pop_back();
    }

    if (token != LLAMA_TOKEN_NULL && !emitted.empty()) {
        size_t start = emitted.size() > piece.size() ? emitted.size() - piece.size() : 0;
        // A piece that completes a character the gate was holding starts in the
        // middle of it: the token goes to the first byte of that character
        while (start > 0 && (static_cast<unsigned char>(emitted[start]) & 0xC0) == 0x80) {
            start--;
        }
        starts.emplace_back(text.size() + start, token);
    }

    text += emitted;
    return emitted;
}

common_chat_input generated_token_index::chat_input(const std::string & text) const
{
    common_chat_input input(text);
    for (const auto & [pos, token] : starts) {
        if (pos < input.tokens.size()) {
            input.tokens[pos] = token;
        }
    }
    return input;
}

const common_chat_input & prompt_chat_input::get(const llama_vocab * vocab, const std::string & text)
{
    if (input.text != text) {
        input = vocab ? common_chat_input_tokenize(vocab, text) : common_chat_input(text);
    }
    return input;
}


void llama_rn_context::cleanupThreadpools() {
    if (ctx != nullptr && (threadpool != nullptr || threadpool_batch != nullptr)) {
        llama_detach_threadpool(ctx);
    }

    if (threadpool_batch != nullptr) {
        ggml_threadpool_free(threadpool_batch);
        threadpool_batch = nullptr;
    }

    if (threadpool != nullptr) {
        ggml_threadpool_free(threadpool);
        threadpool = nullptr;
    }
}

bool llama_rn_context::attachThreadpoolsIfAvailable() {
    if (ctx == nullptr) {
        return false;
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        LOG_WARNING("No CPU backend available; skipping threadpool attachment");
        return false;
    }

    cleanupThreadpools();

    ggml_threadpool_params tpp =
        ggml_threadpool_params_from_cpu_params(params.cpuparams);
    ggml_threadpool_params tpp_batch =
        ggml_threadpool_params_from_cpu_params(params.cpuparams_batch);

    if (tpp.n_threads <= 0) {
        LOG_WARNING("Skipping threadpool attachment (n_threads = %d)", tpp.n_threads);
        return false;
    }

    bool need_batch_pool =
        !ggml_threadpool_params_match(&tpp, &tpp_batch) && tpp_batch.n_threads > 0;

    ggml_threadpool *new_batch = nullptr;
    if (need_batch_pool) {
        new_batch = ggml_threadpool_new(&tpp_batch);
        if (new_batch == nullptr) {
            LOG_WARNING("Failed to create batch threadpool (n_threads=%d)", tpp_batch.n_threads);
            return false;
        }
        tpp.paused = true;
    }

    ggml_threadpool *new_threadpool = ggml_threadpool_new(&tpp);
    if (new_threadpool == nullptr) {
        LOG_WARNING("Failed to create threadpool (n_threads=%d)", tpp.n_threads);
        if (new_batch != nullptr) {
            ggml_threadpool_free(new_batch);
        }
        return false;
    }

    llama_attach_threadpool(ctx, new_threadpool, new_batch);
    threadpool = new_threadpool;
    threadpool_batch = new_batch;
    LOG_INFO("Attached ggml threadpool (n_threads=%d, n_threads_batch=%d)",
             tpp.n_threads,
             threadpool_batch ? tpp_batch.n_threads : tpp.n_threads);
    return true;
}

llama_rn_context::~llama_rn_context() {
    // Disable parallel mode first (cleans up slot_manager)
    disableParallelMode();

    removeLoraAdapters();
    cleanupThreadpools();

    if (completion != nullptr) {
        delete completion;
        completion = nullptr;
    }

    releaseMultimodal();
    releaseVocoder();
}

// ---- Vulkan safety (Xclipse phones; Mali and PowerVR refused) ---------------------------------------------
// A Vulkan driver can refuse one of ggml's shaders the first time a model runs (seen on Adreno: "compute
// pipeline creation failed ... vk::UnknownError"). ggml-vulkan builds its pipelines when a graph first needs
// them, so the refusal is an exception during the load's warm-up runs. loadModel then loads the model again
// on the CPU and says why in gpu_fallback_reason: never an abort, never a silent fallback. A Vulkan device
// that failed once is not used again in this run of the app.
static std::mutex g_vulkan_failure_mutex;
static std::string g_vulkan_failure;

static bool is_vulkan_device(ggml_backend_dev_t dev) {
    if (dev == nullptr) return false;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * name = reg != nullptr ? ggml_backend_reg_name(reg) : nullptr;
    return name != nullptr && strcmp(name, "Vulkan") == 0;
}

// Vulkan runs only on Samsung Xclipse GPUs (an S24's Xclipse 940 matched the CPU word for word and read prompts 3.5x
// faster, Test Lab 26 Dec 2026). Others are refused: Mali (G68, G78, G715 slower than their CPU; G610 crashed), Adreno (its driver fails ggml's shaders; on a Nord 5 it was slower than the
// CPU and lost the device) and PowerVR (a Pixel 10's DXT-48 answered "8888..." with no error, same Test Lab run).
static bool is_refused_vulkan_device(ggml_backend_dev_t dev) {
    if (!is_vulkan_device(dev)) return false;
    const char * desc = ggml_backend_dev_description(dev);
    if (desc == nullptr) return true;
    return strstr(desc, "Xclipse") == nullptr;
}

static std::string refused_vulkan_reason(const common_params & p);

// The GPUs this load can put work on: the listed ones, or every GPU when the list is empty (llama.cpp's
// own pick). A listed GPU counts even with no layers on it, since big batches can still go there (op offload).
static std::vector<ggml_backend_dev_t> load_gpus(const common_params & p) {
    std::vector<ggml_backend_dev_t> gpus;
    if (p.devices.empty()) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) gpus.push_back(dev);
        }
    } else {
        for (auto dev : p.devices) {
            if (dev != nullptr) gpus.push_back(dev);
        }
    }
    return gpus;
}

static bool load_uses_vulkan(const common_params & p, bool refused_only = false) {
    for (auto dev : load_gpus(p)) {
        if (refused_only ? is_refused_vulkan_device(dev) : is_vulkan_device(dev)) return true;
    }
    return false;
}

// Takes Vulkan devices (all, or only refused ones) off the load. The list stays null-terminated, so an empty
// one means the CPU alone and llama.cpp does not fall back to its own GPU pick.
static void drop_vulkan_devices(common_params & p, bool refused_only) {
    std::vector<ggml_backend_dev_t> kept;
    for (auto dev : load_gpus(p)) {
        if (refused_only ? is_refused_vulkan_device(dev) : is_vulkan_device(dev)) continue;
        kept.push_back(dev);
    }
    kept.push_back(nullptr);
    p.devices = kept;
}

static std::string refused_vulkan_reason(const common_params & p) {
    for (auto dev : load_gpus(p)) {
        if (is_refused_vulkan_device(dev)) {
            const char * desc = ggml_backend_dev_description(dev);
            return std::string("Vulkan is used only on Samsung Xclipse GPUs, not on ") + (desc ? desc : "this GPU");
        }
    }
    return "";
}

// Builds the Vulkan pipelines a reply needs, so a driver that refuses one fails here, at load, where the CPU
// can take over, and not in the middle of a reply: one full batch (prompt processing), then one token
// (generation). common_init's own warm-up runs only one or two tokens.
static void warm_up_vulkan(llama_context * lctx) {
    const llama_model * model = llama_get_model(lctx);
    if (!llama_model_has_decoder(model) || llama_model_has_encoder(model)) return;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_token tok = llama_vocab_bos(vocab);
    if (tok == LLAMA_TOKEN_NULL) tok = 0;
    const int n_full = std::max(1, std::min({ (int) llama_n_batch(lctx), (int) llama_n_ubatch(lctx),
                                              (int) llama_n_ctx(lctx) / 2, 512 }));
    for (int n : { n_full, 1 }) {
        llama_batch batch = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            batch.token[i] = tok;
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = i == n - 1;
        }
        batch.n_tokens = n;
        const int32_t rc = llama_decode(lctx, batch);
        llama_batch_free(batch);
        llama_memory_clear(llama_get_memory(lctx), true);
        if (rc < 0) {
            throw std::runtime_error("the Vulkan warm-up run failed (llama_decode " + std::to_string(rc) + ")");
        }
    }
    llama_synchronize(lctx);
    llama_perf_context_reset(lctx);
}

// A side model (picture projector, vocoder) that asks for the GPU picks its own backend, Vulkan on Xclipse phones:
// it uses Vulkan only when the main model does, and never after a Vulkan failure in this run or on a refused GPU.
static bool side_model_gpu_ok(bool use_gpu, const char * what, bool main_on_vulkan) {
    if (!use_gpu) return false;
    std::string earlier;
    {
        std::lock_guard<std::mutex> lock(g_vulkan_failure_mutex);
        earlier = g_vulkan_failure;
    }
    bool vulkan = false, refused = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        vulkan = vulkan || is_vulkan_device(dev);
        refused = refused || is_refused_vulkan_device(dev);
    }
    if (vulkan && !main_on_vulkan && earlier.empty() && !refused) {
        // Vulkan is opt-in (it can be slower than the CPU): a side model follows the main model's choice.
        LOG_INFO("%s runs on the CPU: the main model does not use the Vulkan GPU", what);
        return false;
    }
    if (vulkan && (!earlier.empty() || refused)) {
        LOG_WARNING("%s runs on the CPU: %s", what, refused ? "Vulkan is used only on Samsung Xclipse GPUs" : ("the Vulkan GPU failed earlier in this run (" + earlier + ")").c_str());
        return false;
    }
    return true;
}

bool llama_rn_context::loadModel(common_params &params_)
{
    removeLoraAdapters();
    draft_model.reset();
    params = params_;

    // common_init_from_params() now creates its threadpools directly, so CPU
    // defaults must be resolved just as the upstream CLI parser resolves them.
    // In particular, n_threads_batch=-1 means "inherit n_threads"; passing -1
    // to ggml_threadpool_new underflows its worker count.
    postprocess_cpu_params(params.cpuparams);
    postprocess_cpu_params(params.cpuparams_batch, &params.cpuparams);

    // Ensure n_parallel is set to a reasonable default for parallel decoding support
    // This sets n_seq_max in the context, which cannot be changed later
    if (params.n_parallel < 1) {
        params.n_parallel = 8; // Default to support up to 8 parallel slots
        LOG_INFO("Setting n_parallel to default: %d (enables up to %d parallel slots)", params.n_parallel, params.n_parallel);
    } else {
        LOG_INFO("Using n_parallel: %d (enables up to %d parallel slots)", params.n_parallel, params.n_parallel);
    }

    gpu_fallback_reason.clear();
    gpu_fallback_from.clear();
    if (load_uses_vulkan(params)) {
        std::string earlier;
        {
            std::lock_guard<std::mutex> lock(g_vulkan_failure_mutex);
            earlier = g_vulkan_failure;
        }
        if (!earlier.empty()) {
            drop_vulkan_devices(params, false);
            gpu_fallback_reason = "Ran on the CPU: the Vulkan GPU failed earlier in this run (" + earlier + ")";
            gpu_fallback_from = "vulkan";
            LOG_WARNING("%s", gpu_fallback_reason.c_str());
        } else if (load_uses_vulkan(params, true)) {
            // Only Xclipse (see is_refused_vulkan_device). The GPU was asked for and is not used: say why.
            gpu_fallback_reason = "Ran on the CPU: " + refused_vulkan_reason(params);
            gpu_fallback_from = "vulkan";
            drop_vulkan_devices(params, true);
            LOG_WARNING("%s", gpu_fallback_reason.c_str());
        }
    }

    const bool vulkan_load = load_uses_vulkan(params);
    if (vulkan_load) {
        try {
            llama_init = common_init_from_params(params);
            if (llama_init != nullptr && llama_init->context() != nullptr) {
                warm_up_vulkan(llama_init->context());
            }
        } catch (const std::exception & e) {
            const std::string what = e.what();
            {
                std::lock_guard<std::mutex> lock(g_vulkan_failure_mutex);
                g_vulkan_failure = what;
            }
            gpu_fallback_reason = "Ran on the CPU: the Vulkan GPU failed to run this model (" + what + ")";
            gpu_fallback_from = "vulkan";
            LOG_ERROR("%s; loading it again on the CPU", gpu_fallback_reason.c_str());
            llama_init.reset();
            drop_vulkan_devices(params, false);
            llama_init = common_init_from_params(params);
        }
    } else {
        llama_init = common_init_from_params(params);
    }
    // A hybrid or recurrent model on an OpenCL GPU that answers it wrongly (rn-gpu-policy.h) loads again on
    // the CPU, and the app is told why: never a wrong answer, never a silent fallback.
    if (llama_init != nullptr && llama_init->model() != nullptr) {
        const llama_model * m = llama_init->model();
        if (llama_model_is_recurrent(m) || llama_model_is_hybrid(m)) {
            std::string refusal;
            char arch[64] = "";
            llama_model_meta_val_str(m, "general.architecture", arch, sizeof(arch));
            for (const auto & dev_info : m->devices) {
                if (dev_info.dev == nullptr || strncmp(ggml_backend_dev_name(dev_info.dev), "GPUOpenCL", 9) != 0) continue;
                refusal = rnllama::opencl_hybrid_refusal(ggml_backend_dev_description(dev_info.dev), arch);
                if (!refusal.empty()) break;
            }
            const char * refused_from = "opencl";
#if defined(GGML_USE_HEXAGON)
            if (refusal.empty()) {
                for (const auto & dev_info : m->devices) {
                    if (dev_info.dev == nullptr || strncmp(ggml_backend_dev_name(dev_info.dev), "HTP", 3) != 0) continue;
                    refusal = rnllama::npu_hybrid_refusal(arch, rnllama::npu_hmx_off(ggml_backend_hexagon_hmx_mode()),
                                                         ggml_backend_hexagon_hvx_q8_scale_f32());
                    if (!refusal.empty()) { refused_from = "hexagon"; break; }
                }
            }
#endif
            if (!refusal.empty() && allow_opencl_hold) {
                LOG_ERROR("!!! loadModel: OpenCL GUARD BYPASSED (allow_opencl_hold, test only) - %s, kept on the GPU !!!", refusal.c_str());
                refusal.clear();
            }
            if (!refusal.empty()) {
                gpu_fallback_reason = "Ran on the CPU: " + refusal;
                gpu_fallback_from = refused_from;
                LOG_WARNING("%s; loading it again on the CPU", gpu_fallback_reason.c_str());
                llama_init.reset();
                params.devices = { nullptr };
                params.n_gpu_layers = 0;
                llama_init = common_init_from_params(params);
            }
        }
    }
    model = llama_init != nullptr ? llama_init->model() : nullptr;
    ctx = llama_init != nullptr ? llama_init->context() : nullptr;

    // common_init_from_params() can fail after loading the model but before
    // constructing the context, so both pointers must be validated here.
    if (model == nullptr || ctx == nullptr) {
        if (model == nullptr) {
            LOG_ERROR("unable to load model: %s", params_.model.path.c_str());
        } else {
            LOG_ERROR("unable to initialize context for model: %s", params_.model.path.c_str());
        }
        return false;
    }
    default_samplers = params.sampling.samplers;
    {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        eog_tokens.clear();
        for (llama_token t = 0; t < llama_vocab_n_tokens(vocab); ++t) {
            if (llama_vocab_is_eog(vocab, t)) eog_tokens.push_back(t);
        }
    }

    npu_note.clear();
#if defined(GGML_USE_HEXAGON)
    {
        // The NPU was dropped at start (its first session failed or did not answer): say so even though no HTP
        // device is left on this model, so a load that asked for the NPU is not a silent CPU/GPU run.
        const char * dev_note = ggml_backend_hexagon_devices_note();
        if (dev_note != nullptr && std::strstr(dev_note, "the NPU is off") != nullptr) {
            npu_note = dev_note;
            LOG_WARNING("loadModel: %s", npu_note.c_str());
        }
    }
    if (llama_init && llama_init->model() != nullptr) {
        for (const auto & dev_info : llama_init->model()->devices) {
            const char * name = dev_info.dev ? ggml_backend_dev_name(dev_info.dev) : nullptr;
            if (name && std::strncmp(name, "HTP", 3) == 0) {
                npu_note = rnllama::npu_note_for(ggml_backend_hexagon_hmx_mode(), ggml_backend_hexagon_note());
                const char * dev_note = ggml_backend_hexagon_devices_note();
                if (dev_note != nullptr && dev_note[0] != '\0') {
                    npu_note = npu_note.empty() ? std::string(dev_note) : npu_note + "; " + dev_note;
                }
                if (!npu_note.empty()) LOG_WARNING("loadModel: %s", npu_note.c_str());
                break;
            }
        }
    }
#endif
    // Load the draft file for every type that drafts with a model: a draft head (MTP, EAGLE-3,
    // the DFlash family) or a standalone draft model.
    if (params.speculative.has_dft() && speculative_uses_draft_context(params.speculative)) {
        const auto & draft_params = params.speculative.draft;
        common_params params_dft = params;
        params_dft.devices = draft_params.devices;
        // The draft model follows the main one: off Vulkan if it failed, never on a refused Vulkan GPU.
        if (!gpu_fallback_reason.empty()) {
            drop_vulkan_devices(params_dft, false);
        } else if (load_uses_vulkan(params_dft, true)) {
            drop_vulkan_devices(params_dft, true);
        }
        params_dft.model = draft_params.mparams;
        params_dft.n_gpu_layers = draft_params.n_gpu_layers;
        params_dft.cache_type_k = draft_params.cache_type_k;
        params_dft.cache_type_v = draft_params.cache_type_v;
        params_dft.tensor_buft_overrides = draft_params.tensor_buft_overrides;

        if (draft_params.cpuparams.n_threads > 0) {
            params_dft.cpuparams.n_threads = draft_params.cpuparams.n_threads;
            params_dft.cpuparams_batch.n_threads = draft_params.cpuparams_batch.n_threads;
        }

        auto mparams_dft = common_model_params_to_llama(params_dft);
        LOG_INFO("Loading draft model: %s", params_dft.model.path.c_str());
        draft_model.reset(llama_model_load_from_file(params_dft.model.path.c_str(), mparams_dft));
        if (draft_model == nullptr) {
            LOG_ERROR("unable to load draft model: %s", params_dft.model.path.c_str());
            return false;
        }
    }

    templates = common_chat_templates_init(model, params.chat_template);
    n_ctx = llama_n_ctx(ctx);

    // Init-time adapters are already loaded and applied by common_init_from_params().
    // Mirror the resulting adapter metadata so getLoadedLoraAdapters() reflects reality
    // without forcing a second load/apply pass in the JSI layer.
    lora = params.lora_adapters;
    owned_lora.clear();
    for (auto &la : lora) {
        populate_lora_metadata(la);
    }

    // Log the actual n_seq_max that was set
    uint32_t n_seq_max = llama_n_seq_max(ctx);
    LOG_INFO("Context initialized with n_seq_max = %u", n_seq_max);

    // Initialize completion context
    if (completion != nullptr) {
        delete completion;
    }
    completion = new llama_rn_context_completion(this);

    try {
        decision.init(model);
    } catch (const std::exception & e) {
        // the model stays usable for anything else, decide() reports that it cannot answer
        LOG_ERROR("failed to init decision model: %s", e.what());
        decision.type   = COMMON_DECISION_TYPE_UNKNOWN;
        decision.legacy = false;
        decision.error  = e.what();
    }

    // Initialize context shift flag
    LOG_INFO("ctx_shift: %s", params.ctx_shift ? "enabled" : "disabled");

    // We can uncomment for debugging or after this fix: https://github.com/ggerganov/llama.cpp/pull/11101
    // LOG_INFO("%s\n", common_params_get_system_info(params).c_str());

    return true;
}

bool llama_rn_context::canGenerateText() const {
    return decision.can_generate_text();
}

std::string llama_rn_context::modelName() const {
    char buf[256];
    if (llama_model_meta_val_str(model, "general.name", buf, sizeof(buf)) > 0) {
        return buf;
    }
    const std::string & path = params.model.path;
    return path.substr(path.find_last_of("/\\") + 1);
}

mtmd_context * llama_rn_context::decisionMtmdContext() const {
    return isMultimodalEnabled() ? mtmd_wrapper->mtmd_ctx : nullptr;
}

json llama_rn_context::decide(const json & body) {
    if (!decision.is_decision_model()) {
        throw std::runtime_error("This model is not a decision model");
    }
    if (parallel_mode_enabled) {
        // clearing the memory would drop the sequences of the slots
        throw std::runtime_error("Parallel mode is enabled, use parallel.decide()");
    }
    const auto request = decision.parse_request(to_common_json(body));
    decision.check_context(ctx);
    mtmd_context * mctx = decisionMtmdContext();
    const auto prompts = decision.fill_prompts(request, mctx);

    // the prompts take over the completion's sequence
    llama_memory_t mem = llama_get_memory(ctx);
    auto reset = [&]() {
        clearCache(true);
        if (completion != nullptr) {
            completion->rewind();
        }
    };
    reset();

    std::vector<std::vector<float>> scores;
    llama_rn_decision_cache cache;
    try {
        for (const auto & prompt : prompts) {
            scores.push_back(llama_rn_decision_eval(ctx, 0, prompt, cache, mctx));
        }
    } catch (...) {
        reset();
        throw;
    }
    reset();

    return from_common_json(decision.format_result(request, prompts, scores, modelName()));
}

bool llama_rn_context::hasDraftModel() const {
    return draft_model != nullptr;
}

llama_model * llama_rn_context::getMTPDraftModel() const {
    return draft_model != nullptr ? draft_model.get() : model;
}

llama_context * llama_rn_context::createMTPDraftContext(const common_params &params_for_context) const {
    llama_model * model_dft = getMTPDraftModel();
    if (model_dft == nullptr || ctx == nullptr ||
        !speculative_uses_draft_context(params_for_context.speculative)) {
        return nullptr;
    }

    auto cparams = common_context_params_to_llama(common_base_params_to_speculative(params_for_context));

    // A draft head (MTP, EAGLE-3, the DFlash family) reads the target's hidden states, so its
    // context is tied to the target context (ctx_other); a classic standalone draft model
    // (draft-simple) needs a regular, independent context with its own KV cache.
    const bool is_mtp = has_speculative_type(params_for_context.speculative, COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
    cparams.ctx_type = is_mtp ? LLAMA_CONTEXT_TYPE_MTP : LLAMA_CONTEXT_TYPE_DEFAULT;
    if (!has_speculative_type(params_for_context.speculative, COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE)) {
        cparams.n_rs_seq = 0;
        cparams.ctx_other = ctx;
    }

    return llama_init_from_model(model_dft, cparams);
}


bool llama_rn_context::validateModelChatTemplate(bool use_jinja, const char *name) const {
    const char * tmpl = llama_model_chat_template(model, name);
    if (tmpl == nullptr) {
      return false;
    }
    return common_chat_verify_template(tmpl, use_jinja);
}

// Whether the chat template's non-lazy grammar accepts its own generation
// prompt, fed the way common_sampler_init() does.
static bool grammar_accepts_generation_prompt(const llama_vocab * vocab, const common_chat_params & chat) {
    if (vocab == nullptr || chat.grammar.empty() || chat.grammar_lazy || chat.generation_prompt.empty()) {
        return true;
    }
    llama_sampler * grammar = llama_sampler_init_grammar(vocab, chat.grammar.c_str(), "root");
    if (grammar == nullptr) {
        return true;
    }
    bool accepted = true;
    try {
        const std::vector<llama_token> tokens = common_tokenize(vocab, chat.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            const std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && !piece.empty() && std::isspace((unsigned char) piece[0]) &&
                !std::isspace((unsigned char) chat.generation_prompt[0])) {
                continue; // leading space added by the tokenizer
            }
            llama_sampler_accept(grammar, tokens[i]);
        }
    } catch (const std::exception &) {
        accepted = false;
    }
    llama_sampler_free(grammar);
    return accepted;
}

common_chat_params llama_rn_context::getFormattedChatWithJinja(
        const std::string& messages,
        const std::string& chat_template,
        const std::string& json_schema,
        const std::string& tools,
        const bool& parallel_tool_calls,
        const std::string& tool_choice,
        const bool& enable_thinking,
        const std::string& reasoning_format,
        const bool& add_generation_prompt,
        const std::string& now_str,
        const std::map<std::string, std::string>& chat_template_kwargs,
        const bool& force_pure_content
) const {
    common_chat_templates_inputs inputs;
    inputs.use_jinja = true;
    inputs.messages = common_chat_msgs_parse_oaicompat(common_json::parse(messages));
    auto useTools = !tools.empty();
    if (useTools) {
        inputs.tools = common_chat_tools_parse_oaicompat(common_json::parse(tools));
    }
    inputs.parallel_tool_calls = parallel_tool_calls;
    if (!tool_choice.empty()) {
        // "auto" / "none" / "required", or an OpenAI object ({"type":"function",...}).
        const auto choice = tool_choice.front() == '{' ? common_json::parse(tool_choice) : common_json(tool_choice);
        inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(choice, inputs.tools);
    }
    if (!json_schema.empty()) {
        inputs.json_schema = json_schema;
    }
    inputs.enable_thinking = enable_thinking;
    inputs.reasoning_format = common_reasoning_format_from_name(reasoning_format);
    inputs.add_generation_prompt = add_generation_prompt;

    // Handle now parameter - parse timestamp or use current time
    if (!now_str.empty()) {
        try {
            // Try to parse as timestamp (seconds since epoch)
            auto timestamp = std::stoll(now_str);
            inputs.now = std::chrono::system_clock::from_time_t(timestamp);
        } catch (...) {
            // If parsing fails, use current time
            inputs.now = std::chrono::system_clock::now();
        }
    }

    inputs.chat_template_kwargs = chat_template_kwargs;
    inputs.force_pure_content = force_pure_content;

    // If chat_template is provided, create new one and use it (probably slow)
    common_chat_templates_ptr custom_templates;
    if (!chat_template.empty()) {
        custom_templates = common_chat_templates_init(model, chat_template);
    }
    const common_chat_templates * tmpls = custom_templates ? custom_templates.get() : templates.get();

    common_chat_params chat = common_chat_templates_apply(tmpls, inputs);

    // Without reasoning extraction some templates' grammars miss the thinking
    // block the template puts in the generation prompt (e.g. Qwen3 with
    // thinking disabled) and reject it: fall back to extracting.
    const llama_vocab * vocab = model ? llama_model_get_vocab(model) : nullptr;
    if (inputs.reasoning_format == COMMON_REASONING_FORMAT_NONE &&
        !grammar_accepts_generation_prompt(vocab, chat)) {
        inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
        common_chat_params extracted = common_chat_templates_apply(tmpls, inputs);
        if (grammar_accepts_generation_prompt(vocab, extracted)) {
            return extracted;
        }
    }
    return chat;
}

std::string llama_rn_context::getFormattedChat(
  const std::string &messages,
  const std::string &chat_template
) const {
    common_chat_templates_inputs inputs;
    inputs.messages = common_chat_msgs_parse_oaicompat(common_json::parse(messages));
    inputs.use_jinja = false;

    // If chat_template is provided, create new one and use it (probably slow)
    if (!chat_template.empty()) {
        auto tmps = common_chat_templates_init(model, chat_template);
        return common_chat_templates_apply(tmps.get(), inputs).prompt.str();
    } else {
        return common_chat_templates_apply(templates.get(), inputs).prompt.str();
    }
}

llama_rn_tokenize_result llama_rn_context::tokenize(const std::string &text, const std::vector<std::string> &media_paths) {
  if (media_paths.size() > 0) {
      if (!isMultimodalEnabled()) {
          throw std::runtime_error("Multimodal is not enabled but media paths are provided");
      }
      auto result = tokenizeWithMedia(mtmd_wrapper, text, media_paths);
      mtmd_input_chunks_free(result.chunks);
      llama_rn_tokenize_result tokenize_result;
      tokenize_result.tokens = result.tokens;
      tokenize_result.has_media = true;
      tokenize_result.bitmap_hashes = result.bitmap_hashes;
      tokenize_result.chunk_pos = result.chunk_pos;
      tokenize_result.chunk_pos_media = result.chunk_pos_media;
      return tokenize_result;
  }
  std::vector<llama_token> text_tokens;
  text_tokens = common_tokenize(ctx, text, /* add_special= */ false, /* parse_special= */ true);
  llama_rn_tokenize_result tokenize_result;
  tokenize_result.tokens = text_tokens;
  tokenize_result.has_media = false;
  tokenize_result.bitmap_hashes = {};
  tokenize_result.chunk_pos = {};
  tokenize_result.chunk_pos_media = {};
  return tokenize_result;
}

void llama_rn_context::applyLoraAdapters(std::vector<common_adapter_lora_info> lora) {
    if (model == nullptr || ctx == nullptr) {
        throw std::runtime_error("Cannot apply LoRA adapters: context is not initialized");
    }

    std::vector<llama_adapter_lora_ptr> loaded_adapters;
    loaded_adapters.reserve(lora.size());

    for (auto &la : lora) {
        llama_adapter_lora_ptr adapter(llama_adapter_lora_init(model, la.path.c_str()));
        if (adapter == nullptr) {
            throw std::runtime_error(
                "Failed to apply LoRA adapter '" + la.path +
                "'. Check native logs for the detailed loader error. The adapter may not match the loaded base model."
            );
        }

        la.ptr = adapter.get();
        populate_lora_metadata(la);
        loaded_adapters.emplace_back(std::move(adapter));
    }

    common_set_adapter_lora(ctx, lora);
    this->lora = std::move(lora);
    clear_init_lora_ownership(llama_init);
    owned_lora = std::move(loaded_adapters);
}

void llama_rn_context::removeLoraAdapters() {
    if (ctx != nullptr) {
        std::vector<common_adapter_lora_info> empty_lora;
        common_set_adapter_lora(ctx, empty_lora); // apply empty list
    }

    this->lora.clear();
    clear_init_lora_ownership(llama_init);
    owned_lora.clear();
}

std::vector<common_adapter_lora_info> llama_rn_context::getLoadedLoraAdapters() {
    return this->lora;
}

bool llama_rn_context::initMultimodal(const std::string &mmproj_path, bool use_gpu, int image_min_tokens, int image_max_tokens) {
    try {
        use_gpu = side_model_gpu_ok(use_gpu, "The picture model", load_uses_vulkan(params));
        mtmd_wrapper = new llama_rn_context_mtmd(mmproj_path, use_gpu, model, ctx, params, has_multimodal, params, image_min_tokens, image_max_tokens);
        return true;
    } catch (const std::exception& e) {
        LOG_ERROR("[DEBUG] Failed to initialize multimodal: %s", e.what());
        return false;
    }
}

void llama_rn_context::holdBackEndOfGeneration(int idx) const {
    float * logits = llama_get_logits_ith(ctx, idx);
    if (logits == nullptr) return;
    for (llama_token t : eog_tokens) logits[t] = -INFINITY;
}

bool llama_rn_context::isMultimodalEnabled() const {
    return mtmd_wrapper != nullptr && mtmd_wrapper->isEnabled(has_multimodal);
}

bool llama_rn_context::isMultimodalSupportVision() const {
    return isMultimodalEnabled() && mtmd_wrapper->supportVision();
}

bool llama_rn_context::isMultimodalSupportAudio() const {
    return isMultimodalEnabled() && mtmd_wrapper->supportAudio();
}

void llama_rn_context::releaseMultimodal() {
    if (mtmd_wrapper != nullptr) {
        delete mtmd_wrapper;
        mtmd_wrapper = nullptr;
        has_multimodal = false;
    }
}

std::vector<std::string> llama_rn_context::getMediaHashes() const {
    if (mtmd_wrapper == nullptr) {
        return {};
    }
    return mtmd_wrapper->bitmap_past_hashes;
}

void llama_rn_context::setMediaHashes(const std::vector<std::string> &hashes) {
    if (mtmd_wrapper != nullptr) {
        mtmd_wrapper->bitmap_past_hashes = hashes;
    }
}

bool llama_rn_context::initVocoder(const std::string &vocoder_model_path, int batch_size, bool use_gpu,
                                   const std::vector<std::string> &kv_overrides) {
    (void) batch_size;   // codec.cpp sizes its own decode
    try {
        // One vocoder per context: releaseVocoder() before loading another.
        if (tts_wrapper != nullptr) throw std::runtime_error("a vocoder is already loaded; call releaseVocoder() first");
        use_gpu = side_model_gpu_ok(use_gpu, "The voice model", load_uses_vulkan(params));
        std::unique_ptr<llama_rn_context_tts> next(new llama_rn_context_tts(
            vocoder_model_path, params.model.path, use_gpu, kv_overrides, params.cpuparams.n_threads));
        const std::string why = next->checkBackbone(this);
        if (!why.empty()) throw std::runtime_error(why);
        tts_wrapper = next.release();
        has_vocoder = true;
        return true;
    } catch (const std::exception& e) {
        LOG_ERROR("initVocoder: %s", e.what());
        return false;
    }
}

bool llama_rn_context::isVocoderEnabled() const {
    return has_vocoder && tts_wrapper != nullptr;
}

void llama_rn_context::releaseVocoder() {
    if (tts_wrapper != nullptr) {
        delete tts_wrapper;
        tts_wrapper = nullptr;
    }
    has_vocoder = false;
}

// Enable parallel decoding mode
void llama_rn_context::enableParallelMode(int32_t n_parallel, int32_t n_batch) {
    if (ctx == nullptr) {
        LOG_ERROR("Cannot enable parallel mode: context not initialized");
        throw std::runtime_error("Cannot enable parallel mode: context not initialized");
    }

    // Verify n_seq_max is sufficient for requested parallel slots
    uint32_t n_seq_max = llama_n_seq_max(ctx);
    if (n_seq_max < (uint32_t)n_parallel) {
        LOG_ERROR("Context n_seq_max (%u) is less than requested parallel slots (%d). Context was initialized with n_parallel=%d",
                  n_seq_max, n_parallel, params.n_parallel);
        LOG_ERROR("To use %d parallel slots, reinitialize the context with n_parallel >= %d", n_parallel, n_parallel);

        char error_msg[512];
        snprintf(error_msg, sizeof(error_msg),
                "Failed to enable parallel mode with %d slots. Context n_seq_max (%u) is less than requested. "
                "Context was initialized with n_parallel=%d. To use %d parallel slots, reinitialize the context with n_parallel >= %d",
                n_parallel, n_seq_max, params.n_parallel, n_parallel, n_parallel);
        throw std::runtime_error(error_msg);
    }

    // If parallel mode is already enabled, reconfigure it
    if (parallel_mode_enabled) {
        LOG_INFO("Reconfiguring parallel mode to %d slots, batch size %d", n_parallel, n_batch);
        // Clean up existing slot manager
        if (slot_manager != nullptr) {
            delete slot_manager;
            slot_manager = nullptr;
        }
    } else {
        LOG_INFO("Enabling parallel mode with %d slots, batch size %d (n_seq_max=%u)", n_parallel, n_batch, n_seq_max);
    }

    // Create slot manager
    slot_manager = new llama_rn_slot_manager(this);
    if (!slot_manager->init(n_parallel, n_batch, n_ctx)) {
        LOG_ERROR("Failed to initialize slot manager");
        delete slot_manager;
        slot_manager = nullptr;

        char error_msg[256];
        snprintf(error_msg, sizeof(error_msg),
                "Failed to initialize slot manager with %d slots and batch size %d",
                n_parallel, n_batch);
        throw std::runtime_error(error_msg);
    }

    parallel_mode_enabled = true;

    LOG_INFO("Parallel mode enabled successfully with %d slots", n_parallel);
}

// Disable parallel decoding mode
void llama_rn_context::disableParallelMode() {
    if (!parallel_mode_enabled) {
        return;
    }

    LOG_INFO("Disabling parallel mode");

    if (slot_manager != nullptr) {
        delete slot_manager;
        slot_manager = nullptr;
    }

    parallel_mode_enabled = false;

    LOG_INFO("Parallel mode disabled");
}

void llama_rn_context::clearCache(bool clear_data) {
    if (ctx == nullptr) {
        LOG_WARNING("Cannot clear cache: context not initialized");
        return;
    }

    auto * kv = llama_get_memory(ctx);
    if (kv == nullptr) {
        LOG_WARNING("Cannot clear cache: memory not available");
        return;
    }

    llama_memory_clear(kv, clear_data);

    // the media the completion evaluated is gone with the memory
    if (mtmd_wrapper != nullptr) {
        mtmd_wrapper->bitmap_past_hashes.clear();
    }

    if (completion != nullptr) {
        completion->embd.clear();
        completion->n_past = 0;
        completion->clearStateCheckpoints();
        LOG_INFO("Cache cleared and completion state reset (clear_data=%s)", clear_data ? "true" : "false");
    } else {
        LOG_INFO("Cache cleared (clear_data=%s)", clear_data ? "true" : "false");
    }
}

struct llama_rn_context::held_state {
    std::vector<uint8_t> data;
    std::vector<llama_token> embd;
    std::vector<rn_state_checkpoint> checkpoints;
    std::vector<std::string> media_hashes;
    llama_pos n_past = 0;
};

void llama_rn_context::loadSessionFile(const std::string &path) {
        auto& embd = completion->embd;

        size_t n_token_count_out = 0;
        embd.resize(llama_n_ctx(ctx));
        if (!llama_state_load_file(ctx, path.c_str(), embd.data(), embd.size(), &n_token_count_out)) {
             throw std::runtime_error("Failed to load session");
        }
        // Keep LLAMA_TOKEN_NULL media placeholders: they hold the positions of
        // media evaluated into the restored memory
        embd.resize(n_token_count_out);

        // The restored memory may hold more positions than the token list
        // (legacy files saved from multimodal sequences or trimmed saves).
        // Reconcile so the next completion can resume; degrade to an empty
        // cache when the memory cannot be rolled back. M-RoPE media histories
        // legitimately hold fewer time positions than placeholder tokens -
        // but only when placeholders are actually present; for a text-only
        // token list a lagging frontier can only mean an inconsistent file.
        auto * kv = llama_get_memory(ctx);
        const llama_pos n_tokens = (llama_pos) embd.size();
        const llama_pos pos_max = llama_memory_seq_pos_max(kv, 0);
        const bool mrope_media = model_uses_mrope(model) &&
            std::find(embd.begin(), embd.end(), LLAMA_TOKEN_NULL) != embd.end();
        bool resumable = pos_max + 1 == n_tokens ||
                         (mrope_media && pos_max >= 0 && pos_max + 1 < n_tokens);
        if (!resumable && pos_max + 1 > n_tokens) {
            resumable = llama_memory_seq_rm(kv, 0, n_tokens, -1) &&
                        llama_memory_seq_pos_max(kv, 0) + 1 == n_tokens;
            if (resumable) {
                // SWA caches prune cells behind the attention window; after
                // rolling back, the window ending at n_tokens must be intact.
                // Recurrent/hybrid models are exempt (their pos_min reflects
                // the recurrent tail; seq_rm itself enforces their safety).
                const bool is_recurrent_or_hybrid =
                    llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
                const int32_t n_swa = params.swa_full ? 0 : llama_model_n_swa(model);
                if (n_swa > 0 && !is_recurrent_or_hybrid) {
                    const llama_pos pos_min = llama_memory_seq_pos_min(kv, 0);
                    resumable = !swa_window_lost(pos_min, n_tokens, n_swa);
                }
            }
        }
        if (!resumable) {
            llama_memory_seq_rm(kv, 0, 0, -1);
            embd.clear();
        }

        // Media identity for placeholder positions; absent for text-only or
        // legacy files (media is then conservatively reprocessed)
        setMediaHashes(embd.empty() ? std::vector<std::string>{}
                                         : read_state_meta(path));

        // Hybrid/recurrent snapshots saved with the file: without them the next
        // message, which always differs near the end, reads the whole chat again
        completion->clearStateCheckpoints();
        if (!embd.empty() && completion->state_cache_enabled) {
            completion->state_checkpoints = read_state_checkpoints(path, model, embd);
            completion->evictStateCheckpoints();
        }

}

int llama_rn_context::saveSessionFile(const std::string &path, int size) {
        // Keep LLAMA_TOKEN_NULL media placeholders: llama_state_save_file
        // serializes the whole memory, so the token list must cover the same
        // positions or the file cannot be resumed
        std::vector<llama_token> session_tokens = completion->embd;

        int default_size = session_tokens.size();
        int save_size = size > 0 && size <= default_size ? size : default_size;

        // Drop any previous sidecar before overwriting the state file so a
        // failure in between can never pair stale hashes with the new file
        write_state_meta(path, {});
        write_state_checkpoints(path, model, {}, {});

        if (!llama_state_save_file(ctx, path.c_str(), session_tokens.data(), save_size)) {
             throw std::runtime_error("Failed to save session");
        }

        // Persist media identity only when the saved prefix actually holds
        // media and no media position was cut off; anything else cannot be
        // verified on reload
        const bool media_retained =
            std::find(session_tokens.begin(), session_tokens.begin() + save_size,
                      LLAMA_TOKEN_NULL) != session_tokens.begin() + save_size &&
            std::find(session_tokens.begin() + save_size, session_tokens.end(),
                      LLAMA_TOKEN_NULL) == session_tokens.end();
        write_state_meta(path, media_retained ? getMediaHashes()
                                                       : std::vector<std::string>{});

        // The newest snapshots within the saved prefix go with it (a trimmed save keeps shorter ones)
        write_state_checkpoints(path, model,
            std::vector<llama_token>(session_tokens.begin(), session_tokens.begin() + save_size),
            completion->state_checkpoints);

        return save_size;
}

bool llama_rn_context::holdState() {
    held.reset();
    if (ctx == nullptr || completion == nullptr || slot_manager != nullptr ||
        completion->spec != nullptr || completion->embd.empty()) {
        return false;
    }
#ifdef GGML_USE_OPENCL
    // An OpenCL restore is kept only on the Adreno GPUs where a held restore answered the next message the
    // same as reading the history again (rn-gpu-policy.h). Elsewhere the next turn reads its history again
    // (slow), never from a wrong state.
    if (params.n_gpu_layers > 0 && llama_init != nullptr && llama_init->model() != nullptr) {
        const llama_model * m = llama_init->model();
        const bool hybrid = llama_model_is_recurrent(m) || llama_model_is_hybrid(m);
        for (const auto &dev_info : m->devices) {
            if (dev_info.dev != nullptr && strncmp(ggml_backend_dev_name(dev_info.dev), "GPUOpenCL", 9) == 0) {
                const char * desc = ggml_backend_dev_description(dev_info.dev);
                if (rnllama::opencl_hold_allowed(desc, hybrid)) break;
                if (!allow_opencl_hold) {
                    LOG_WARNING("holdState: not on this OpenCL GPU (%s: its state restore is unproven); the next turn reads its history again", desc ? desc : "unknown");
                    return false;
                }
                // Test-only bypass: loud every time, so a stray one in any build shows in logcat.
                LOG_ERROR("!!! holdState: OpenCL GUARD BYPASSED (allow_opencl_hold, test only) - holding state on %s, whose restore is unproven !!!", desc ? desc : "an unknown OpenCL GPU");
                break;
            }
        }
    }
#endif
    auto h = std::make_shared<held_state>();
    try {
        h->data.resize(llama_state_seq_get_size(ctx, 0));
    } catch (const std::bad_alloc &) {
        LOG_WARNING("no memory to hold the chat state");
        return false;
    }
    const size_t written = h->data.empty() ? 0 : llama_state_seq_get_data(ctx, h->data.data(), h->data.size(), 0);
    if (written == 0) {
        return false;
    }
    h->data.resize(written);
    h->embd = completion->embd;
    h->n_past = completion->n_past;
    h->checkpoints = std::move(completion->state_checkpoints);
    completion->clearStateCheckpoints();
    if (mtmd_wrapper != nullptr) {
        h->media_hashes = mtmd_wrapper->bitmap_past_hashes;
    }
    held = std::move(h);
    return true;
}

bool llama_rn_context::restoreHeldState() {
    if (!held || ctx == nullptr || completion == nullptr) {
        return false;
    }
    auto h = std::move(held);
    clearCache(false);
    if (llama_state_seq_set_data(ctx, h->data.data(), h->data.size(), 0) == 0) {
        LOG_WARNING("the held chat state could not be restored; the next turn reads its prompt again");
        clearCache(false);
        return false;
    }
    completion->embd = std::move(h->embd);
    completion->n_past = h->n_past;
    completion->state_checkpoints = std::move(h->checkpoints);
    if (mtmd_wrapper != nullptr) {
        mtmd_wrapper->bitmap_past_hashes = std::move(h->media_hashes);
    }
    return true;
}

}
