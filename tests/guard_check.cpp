// guard_check: the load-time backend guards as the app meets them. Loads a model through rn-llama's loadModel on one
// device (GQ_DEV=cpu|HTP|GPUOpenCL, every layer on it, as the app's backend setting does), prints where it really
// runs and why (gpu_fallback_reason / gpu_fallback_from / npu_note), then asks the Measure question (BENCH_QUESTION)
// greedily at prompt lengths +0..4 words (GQ_KS), n_ctx 1024, n_batch 512, n_ubatch GQ_UB (default 128), flash
// attention off. Usage: GQ_DEV=HTP ./guard_check MODEL.gguf
// Prints: GQ load ... / GQ dev=... k=.. n_prompt=.. -> "answer" RIGHT|WRONG
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "rn-llama.h"
#include "common.h"
#include "ggml-backend.h"

using namespace rnllama;

static std::vector<int> ints(const char * e, const char * def) {
    std::vector<int> r; std::string s = e ? e : def;
    for (const char * p = s.c_str(); *p; ) { r.push_back(atoi(p)); while (*p && *p != ',') p++; if (*p == ',') p++; }
    return r;
}

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) { std::fprintf(stderr, "usage: GQ_DEV=cpu|HTP|GPUOpenCL %s model.gguf\n", argv[0]); return 2; }
    const char * want = getenv("GQ_DEV"); const std::string dev = want ? want : "cpu";
    const int ub = getenv("GQ_UB") ? atoi(getenv("GQ_UB")) : 128;

    ggml_backend_load_all();
    common_params params;
    params.model.path = argv[1];
    params.n_ctx = 1024; params.n_batch = 512; params.n_ubatch = ub;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.cpuparams.n_threads = 4;
    if (dev == "cpu") {
        params.n_gpu_layers = 0; params.devices = { nullptr }; params.no_kv_offload = true;
    } else {
        ggml_backend_dev_t d = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t x = ggml_backend_dev_get(i);
            if (std::strstr(ggml_backend_dev_name(x), dev.c_str())) { d = x; break; }
        }
        if (!d) { std::printf("GQ no device matching %s\n", dev.c_str()); return 3; }
        params.devices = { d, nullptr }; params.n_gpu_layers = 99;
    }

    llama_rn_context rn;
    if (!rn.loadModel(params) || rn.model == nullptr || rn.ctx == nullptr) { std::printf("GQ load failed\n"); return 1; }
    std::string where;
    for (const auto & di : rn.model->devices) { if (di.dev) { where += ggml_backend_dev_name(di.dev); where += " "; } }
    char arch[64] = ""; llama_model_meta_val_str(rn.model, "general.architecture", arch, sizeof arch);
    std::printf("GQ load dev=%s arch=%s runs_on=[%s] fallback_from=\"%s\" reason=\"%s\" npu_note=\"%s\"\n", dev.c_str(), arch,
                where.c_str(), rn.gpu_fallback_from.c_str(), rn.gpu_fallback_reason.c_str(), rn.npu_note.c_str());

    const llama_vocab * v = llama_model_get_vocab(rn.model);
    std::string page;
    for (int i = 0; i < 14; i++)
        page += "In the morning the baker opens the shop, lights the oven and puts out warm bread. "
                "The streets are quiet and the first bus comes past at seven. ";
    int right_n = 0, runs = 0;
    for (int k : ints(getenv("GQ_KS"), "0,1,2,3,4")) {
        llama_memory_clear(llama_get_memory(rn.ctx), true);
        std::string prefix; for (int i = 0; i < k; i++) prefix += "Note. ";
        const std::string prompt = prefix + "The secret word is Lisbon. " + page + "The secret word is";
        int n = -llama_tokenize(v, prompt.c_str(), prompt.size(), nullptr, 0, true, true);
        std::vector<llama_token> t(n);
        llama_tokenize(v, prompt.c_str(), prompt.size(), t.data(), n, true, true);
        std::string out; bool ok = true;
        for (int i = 0; i < n && ok; i += 512) {
            llama_batch b = llama_batch_get_one(t.data() + i, std::min(512, n - i));
            ok = llama_decode(rn.ctx, b) == 0;
        }
        llama_sampler * s = llama_sampler_init_greedy();
        for (int i = 0; i < 6 && ok; i++) {
            llama_token id = llama_sampler_sample(s, rn.ctx, -1);
            if (llama_vocab_is_eog(v, id)) break;
            char buf[256]; int m = llama_token_to_piece(v, id, buf, sizeof buf, 0, true); if (m > 0) out.append(buf, m);
            llama_batch b = llama_batch_get_one(&id, 1);
            ok = llama_decode(rn.ctx, b) == 0;
        }
        llama_sampler_free(s);
        if (!ok) out += "[decode fail]";
        const bool right = out.find("Lisbon") != std::string::npos;
        right_n += right; runs++;
        std::printf("GQ dev=%s k=%d n_prompt=%d -> \"%s\" %s\n", dev.c_str(), k, n, out.c_str(), right ? "RIGHT" : "WRONG");
    }
    std::printf("GQ summary dev=%s right %d/%d\n", dev.c_str(), right_n, runs);
    return 0;
}
