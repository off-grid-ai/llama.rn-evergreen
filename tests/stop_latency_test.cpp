// Stop while the prompt is being read.
//
// The app's Stop button sets completion->is_interrupted. Before .10 the prompt
// loop looked at it only after llama_decode returned, so Stop waited for the
// whole 512-token batch (14 s for a 3B on an A52s). From .10 the prompt decode
// has an abort callback and stops between graph nodes.
//
// For each model this test:
//   1. answers prompt A (a long user message + a short question) on a clear
//      cache: the reference answer and the prompt time;
//   2. clears the cache, starts A again and presses Stop part-way through
//      the prompt, and measures how long Stop takes to return;
//   3. asks A again on the cache Stop left: the answer must equal (1);
//   4. continues the chat with a second question (prompt C) and checks it
//      against C answered on a clear cache.
//
// Usage: ./stop_latency_test <model.gguf> [threads=4] [stop_fraction=0.45]
// Exit code 0 when every check passes.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cctype>
#include <tuple>
#include <fstream>
#include <iterator>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "rn-llama.h"
#include "rn-completion.h"
#include "common.h"
#include "nlohmann/json.hpp"

using namespace rnllama;
using json = nlohmann::ordered_json;
using clk = std::chrono::steady_clock;

static double ms_since(clk::time_point t) {
    return std::chrono::duration<double, std::milli>(clk::now() - t).count();
}

struct Run {
    std::string reply;
    double prompt_ms = 0;     // start -> first token
    size_t prompt_tokens = 0;
    size_t reused = 0;        // n_past after loadPrompt
    std::vector<float> first_logits;  // logits that chose the first new token
};

static std::string render(llama_rn_context &ctx, const json &msgs) {
    common_chat_params cp = ctx.getFormattedChatWithJinja(
        msgs.dump(), "", "", "", false, "", /*enable_thinking*/ false, "none",
        /*add_generation_prompt*/ true, "", {}, false);
    return cp.prompt.str();
}

static std::string render_thinking(llama_rn_context &ctx, const json &msgs) {
    common_chat_params cp = ctx.getFormattedChatWithJinja(
        msgs.dump(), "", "", "", false, "", /*enable_thinking*/ true, "none",
        /*add_generation_prompt*/ true, "", {}, false);
    return cp.prompt.str();
}

// What the app sends back for an old reply (llmMessages.ts buildOAIMessages):
// the content only, the reasoning cut.
static std::string content_only(const std::string &raw) {
    const size_t end = raw.find("</think>");
    std::string s = end == std::string::npos ? raw : raw.substr(end + 8);
    const size_t a = s.find_first_not_of(" \n\r\t");
    const size_t b = s.find_last_not_of(" \n\r\t");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

static size_t prompt_c_tokens_hint(llama_rn_context &ctx, const std::string &prompt) {
    const bool add_bos = llama_vocab_get_add_bos(llama_model_get_vocab(ctx.model));
    return ::common_tokenize(ctx.ctx, prompt, add_bos, true).size();
}

static void print_split(llama_rn_context &ctx, const char *label, const std::string &earlier, const std::string &later) {
    const bool add_bos = llama_vocab_get_add_bos(llama_model_get_vocab(ctx.model));
    const auto a = ::common_tokenize(ctx.ctx, earlier, add_bos, true);
    const auto b = ::common_tokenize(ctx.ctx, later, add_bos, true);
    size_t k = 0;
    while (k < a.size() && k < b.size() && a[k] == b[k]) k++;
    auto pieces = [&](const std::vector<llama_token> &t, size_t from, size_t to) {
        std::string out;
        for (size_t i = from; i < std::min(to, t.size()); i++) {
            std::string p = common_token_to_piece(ctx.ctx, t[i]);
            for (auto &ch : p) if (ch == '\n') ch = '|';
            out += "[" + p + "]";
        }
        return out;
    };
    const size_t from = k >= 6 ? k - 6 : 0;
    std::printf("STOPTEST split (%s): earlier prompt %zu tokens, later shares %zu (split %zd before the earlier prompt's end). shared tail %s | earlier goes on %s | later goes on %s\n",
                label, a.size(), k, (ssize_t) a.size() - (ssize_t) k, pieces(a, from, k).c_str(),
                pieces(a, k, k + 6).c_str(), pieces(b, k, k + 6).c_str());
}

static Run answer(llama_rn_context &ctx, const std::string &prompt, int max_new);

// Noise floor: read the prompt cold (no snapshot, no restore) in batches of
// `chunk` tokens, all but the last token, then let answer() take the last token
// and generate. Two chunk sizes give two equally valid one-pass reads.
static Run cold_read(llama_rn_context &ctx, const std::string &prompt, int chunk, int max_new) {
    auto *c = ctx.completion;
    ctx.clearCache(false); c->clearStateCheckpoints();
    const bool add_bos = llama_vocab_get_add_bos(llama_model_get_vocab(ctx.model));
    const auto toks = ::common_tokenize(ctx.ctx, prompt, add_bos, true);
    const size_t upto = toks.size() - 1;
    for (size_t at = 0; at < upto; at += chunk) {
        const int n = (int) std::min<size_t>(chunk, upto - at);
        llama_decode(ctx.ctx, llama_batch_get_one(const_cast<llama_token *>(&toks[at]), n));
    }
    c->embd.assign(toks.begin(), toks.begin() + upto);
    c->n_past = (llama_pos) upto;
    return answer(ctx, prompt, max_new);
}

static Run answer(llama_rn_context &ctx, const std::string &prompt, int max_new) {
    auto *c = ctx.completion;
    ctx.params.prompt = prompt;
    ctx.params.n_predict = max_new;
    {   // RN_THINK_BUDGET: the app's thinking_budget_tokens, wired as JSIParams does (no budget message)
        auto &sp = ctx.params.sampling;
        sp.reasoning_budget_tokens = -1; sp.reasoning_budget_activate_immediately = false;
        sp.reasoning_budget_start.clear(); sp.reasoning_budget_end.clear(); sp.reasoning_budget_forced.clear();
        const char *b = getenv("RN_THINK_BUDGET");
        const bool open = prompt.size() > 12 && prompt.find("<think>", prompt.size() - 12) != std::string::npos;
        if (b && open) {
            sp.reasoning_budget_start = common_tokenize(ctx.ctx, "<think>", false, true);
            sp.reasoning_budget_end.push_back(common_tokenize(ctx.ctx, "</think>", false, true));
            sp.reasoning_budget_forced = common_tokenize(ctx.ctx, "</think>", false, true);
            sp.reasoning_budget_tokens = std::atoi(b);
            sp.reasoning_budget_activate_immediately = true;   // the template opens <think>
        }
    }
    c->rewind();
    c->initSampling();
    Run r;
    const auto t0 = clk::now();
    c->loadPrompt({});
    r.reused = (size_t) c->n_past;
    r.prompt_tokens = c->num_prompt_tokens;
    c->beginCompletion();
    int n = 0;
    while (c->has_next_token && n < max_new) {
        completion_token_output out = c->nextToken();
        if (n == 0) {
            r.prompt_ms = ms_since(t0);
            const float *lg = llama_get_logits_ith(ctx.ctx, -1);
            const int nv = llama_vocab_n_tokens(llama_model_get_vocab(ctx.model));
            if (lg != nullptr) r.first_logits.assign(lg, lg + nv);
        }
        if (out.tok == -1 || c->stopped_eos) break;
        r.reply += out.text;
        n++;
        if (c->stopped_limit) break;
    }
    c->endCompletion();
    return r;
}

int main(int argc, char **argv) {
    // Line-buffered even when redirected to a file (phones, Test Lab), so each STOPTEST line shows as it happens.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [threads] [stop_fraction]\n", argv[0]);
        return 2;
    }
    const std::string model = argv[1];
    const int threads = argc > 2 ? std::atoi(argv[2]) : 4;
    const double stop_fraction = argc > 3 ? std::atof(argv[3]) : 0.45;

    llama_rn_context ctx;
    common_params params;
    params.model.path = model;
    params.n_ctx = getenv("RN_NCTX") ? atoi(getenv("RN_NCTX")) : 8192;
    params.n_batch = 512;   // as the app sets them (llmHelpers.ts: n_batch == n_ubatch)
    params.n_ubatch = 512;
    // RN_NBATCH=4: every prompt step is at most 4 tokens, so each matmul sees 2..4 columns the way an MTP
    // verify or a short prompt tail does (the Adreno 830 Q4_K narrow-kernel bug). Test only.
    if (const char * nb = getenv("RN_NBATCH")) { params.n_batch = params.n_ubatch = std::max(1, atoi(nb)); }
    params.cpuparams.n_threads = threads;
    // RNLLAMA_NGL=99 puts every layer on the GPU (OpenCL on Adreno), as the app's GPU setting does.
    const char *ngl_env = getenv("RNLLAMA_NGL");
    params.n_gpu_layers = ngl_env ? std::atoi(ngl_env) : 0;
    params.no_kv_offload = params.n_gpu_layers == 0;
    // As the app loads on OpenCL (llmHelpers.ts + MOBILE_BACKEND_ROWS.opencl): flash attention off,
    // f16 cache (the default), kv_unified left false (the default).
    if (params.n_gpu_layers > 0) params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.sampling.temp = 0.0f;
    params.sampling.top_k = 1;
    params.sampling.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_TEMP | COMMON_PARAMS_SAMPLING_CONFIG_TOP_K;
    // RN_ALLOW_OPENCL_HOLD=1: test the OpenCL paths the engine refuses by default (the load-time
    // CPU fallback and the state hold), so it is set before the load.
    ctx.allow_opencl_hold = getenv("RN_ALLOW_OPENCL_HOLD") != nullptr;
    if (!ctx.loadModel(params)) { std::fprintf(stderr, "load failed\n"); return 2; }
    if (ctx.completion == nullptr) ctx.completion = new llama_rn_context_completion(&ctx);
    auto *c = ctx.completion;

    std::string notes;
    const int n_notes = getenv("RN_NOTES") ? std::atoi(getenv("RN_NOTES")) : 130;   // smaller chats fit the app's 4096 context
    for (int i = 1; i <= n_notes; i++) {
        notes += "Note " + std::to_string(i) + ": the warehouse in district " + std::to_string(i) +
                 " holds " + std::to_string(i * 37 % 900 + 100) + " crates of apples and " +
                 std::to_string(i * 53 % 400 + 20) + " crates of pears.\n";
    }
    const std::string sys = "You are a helpful assistant. Answer briefly.";
    const std::string q1 = notes + "\nIgnore the notes above. What is the capital of France? Answer in one word.";
    const std::string q2 = "What is the capital of Japan? Answer in one word.";
    const json msgs_a = json::array({{{"role", "system"}, {"content", sys}}, {{"role", "user"}, {"content", q1}}});
    const std::string prompt_a = render(ctx, msgs_a);

    // 1. Reference on a clear cache.
    ctx.clearCache(false); c->clearStateCheckpoints();
    const Run ref_a = answer(ctx, prompt_a, 12);
    const json msgs_c = json::array({{{"role", "system"}, {"content", sys}}, {{"role", "user"}, {"content", q1}},
                                     {{"role", "assistant"}, {"content", ref_a.reply}}, {{"role", "user"}, {"content", q2}}});
    const std::string prompt_c = render(ctx, msgs_c);
    ctx.clearCache(false); c->clearStateCheckpoints();
    const Run ref_c = answer(ctx, prompt_c, 12);

    // 2. Stop part-way through the prompt of A, on a clear cache.
    ctx.clearCache(false); c->clearStateCheckpoints();
    const int stop_after_ms = (int) (ref_a.prompt_ms * stop_fraction);
    ctx.params.prompt = prompt_a;
    ctx.params.n_predict = 12;
    c->rewind();
    c->initSampling();
    c->loadPrompt({});
    c->beginCompletion();
    std::atomic<double> t_stop_ms{-1};
    const auto t0 = clk::now();
    std::thread stopper([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(stop_after_ms));
        t_stop_ms = ms_since(t0);
        c->is_interrupted = true;
    });
    int tokens_before_return = 0;
    while (c->has_next_token && !c->is_interrupted) {
        completion_token_output out = c->nextToken();
        if (out.tok != -1) tokens_before_return++;
    }
    const double t_return_ms = ms_since(t0);
    stopper.join();
    c->endCompletion();
    const double stop_latency_ms = t_return_ms - t_stop_ms.load();
    const llama_pos n_past_after = c->n_past;
    const llama_pos mem_frontier = llama_memory_seq_pos_max(llama_get_memory(ctx.ctx), 0) + 1;
    const bool stopped_in_prompt = tokens_before_return == 0;

    // 3. Ask A again on what Stop left.
    const Run again_a = answer(ctx, prompt_a, 12);
    // 4. Continue the chat.
    const Run after_c = answer(ctx, prompt_c, 12);

    // 5. A later turn: a long new message on top of the chat, Stop part-way
    //    through it. The chat before it should survive (attention cells, or a
    //    hybrid model's snapshot at the reused frontier), and the answer after
    //    must still match a clear cache.
    std::string notes2;
    for (int i = 1; i <= 90; i++) {
        notes2 += "Entry " + std::to_string(i) + ": the train from town " + std::to_string(i) +
                  " leaves at " + std::to_string(i % 12 + 1) + " o'clock with " + std::to_string(i * 29 % 300 + 50) + " passengers.\n";
    }
    const std::string q3 = notes2 + "\nIgnore the entries above. What colour is the sky on a clear day? Answer in one word.";
    json msgs_e = msgs_c;
    msgs_e.push_back({{"role", "assistant"}, {"content", after_c.reply}});
    msgs_e.push_back({{"role", "user"}, {"content", q3}});
    const std::string prompt_e = render(ctx, msgs_e);
    const size_t chat_before = after_c.prompt_tokens;
    ctx.params.prompt = prompt_e;
    ctx.params.n_predict = 12;
    c->rewind(); c->initSampling(); c->loadPrompt({});
    const llama_pos warm_reused = c->n_past;
    c->beginCompletion();
    const double new_tokens = (double) c->num_prompt_tokens - (double) warm_reused;
    const int stop2_ms = (int) (ref_a.prompt_ms / std::max<size_t>(1, ref_a.prompt_tokens) * new_tokens * stop_fraction);
    std::atomic<double> t2_stop{-1};
    const auto t2 = clk::now();
    std::thread stopper2([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(stop2_ms));
        t2_stop = ms_since(t2);
        c->is_interrupted = true;
    });
    int tok2 = 0;
    while (c->has_next_token && !c->is_interrupted) {
        completion_token_output out = c->nextToken();
        if (out.tok != -1) tok2++;
    }
    const double t2_ret = ms_since(t2);
    stopper2.join();
    c->endCompletion();
    const llama_pos warm_kept = c->n_past;
    const Run again_e = answer(ctx, prompt_e, 12);
    // 6. No Stop: a different question right after the same chat, so the cache
    //    has to go back to a snapshot near where this turn's new message starts.
    json msgs_f = msgs_c;
    msgs_f.push_back({{"role", "assistant"}, {"content", after_c.reply}});
    msgs_f.push_back({{"role", "user"}, {"content", "What is the capital of Spain? Answer in one word."}});
    const std::string prompt_f = render(ctx, msgs_f);
    const Run warm_f = answer(ctx, prompt_f, 12);
    ctx.clearCache(false); c->clearStateCheckpoints();
    const Run ref_f = answer(ctx, prompt_f, 12);
    const Run warm_e3 = answer(ctx, prompt_e, 12);
    std::printf("STOPTEST control (no Stop, restore then the same turn): reused %zu/%zu \"%s\"\n", warm_e3.reused, warm_e3.prompt_tokens, warm_e3.reply.c_str());
    const bool ok_f = warm_f.reply == ref_f.reply;
    std::printf("STOPTEST no-stop restore: reused %zu/%zu \"%s\" vs clear-cache \"%s\": %s\n",
                warm_f.reused, warm_f.prompt_tokens, warm_f.reply.c_str(), ref_f.reply.c_str(), ok_f ? "SAME" : "DIFFERENT");
    ctx.clearCache(false); c->clearStateCheckpoints();
    const Run ref_e = answer(ctx, prompt_e, 12);
    const bool ok_e = again_e.reply == ref_e.reply && tok2 == 0 && warm_kept >= warm_reused - 1 &&
                      (ref_e.reply.find("Blue") != std::string::npos || ref_e.reply.find("blue") != std::string::npos);
    std::printf("STOPTEST later turn: chat %zu tokens reused %d, stop at %.0f ms -> %.0f ms (LATENCY %.0f ms), in prompt %s, kept %d; ask again reused %zu/%zu \"%s\" vs clear-cache \"%s\": %s\n",
                chat_before, (int) warm_reused, t2_stop.load(), t2_ret, t2_ret - t2_stop.load(), tok2 == 0 ? "yes" : "NO",
                (int) warm_kept, again_e.reused, again_e.prompt_tokens, again_e.reply.c_str(), ref_e.reply.c_str(), ok_e ? "SAME" : "DIFFERENT");

    // 7. Triage's case: the chat (C plus its finished reply) is followed by a
    //    side prompt over the same history with its own system prompt (like
    //    the "what should they ask next?" suggestion after each reply). Stop
    //    that side prompt part-way, then send the chat's next message. The
    //    chat's snapshot must survive: no more prompt tokens re-read than on
    //    the build without the fix, and the answer right.
    ctx.clearCache(false); c->clearStateCheckpoints();
    json chat = msgs_c;
    {
        const Run warm = answer(ctx, prompt_c, 12); // the chat's reply, as in the app
        chat.push_back({{"role", "assistant"}, {"content", warm.reply}});
    }
    json side = json::array({{{"role", "system"}, {"content", "You suggest the questions a user could ask next. Reply with three short questions."}}});
    for (size_t i = 1; i < chat.size(); i++) side.push_back(chat[i]);
    side.push_back({{"role", "user"}, {"content", "What should they ask next?"}});
    const std::string prompt_side = render(ctx, side);
    ctx.params.prompt = prompt_side;
    ctx.params.n_predict = 12;
    c->rewind(); c->initSampling(); c->loadPrompt({});
    const double side_new = (double) c->num_prompt_tokens - (double) c->n_past;
    c->beginCompletion();
    const int stop3_ms = (int) (ref_a.prompt_ms / std::max<size_t>(1, ref_a.prompt_tokens) * side_new * stop_fraction);
    std::atomic<double> t3_stop{-1};
    const auto t3 = clk::now();
    std::thread stopper3([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(stop3_ms));
        t3_stop = ms_since(t3);
        c->is_interrupted = true;
    });
    int tok3 = 0;
    while (c->has_next_token && !c->is_interrupted) {
        completion_token_output out = c->nextToken();
        if (out.tok != -1) tok3++;
    }
    const double t3_ret = ms_since(t3);
    stopper3.join();
    c->endCompletion();
    json next = chat;
    next.push_back({{"role", "user"}, {"content", "What is the capital of Germany? Answer in one word."}});
    const std::string prompt_next = render(ctx, next);
    const auto t_next = clk::now();
    const Run after_side = answer(ctx, prompt_next, 12);
    const double next_first_word_ms = ms_since(t_next) - 0; // includes the reply tokens; prompt_ms below is to first token
    (void) next_first_word_ms;
    ctx.clearCache(false); c->clearStateCheckpoints();
    const Run ref_next = answer(ctx, prompt_next, 12);
    const bool ok_side = after_side.reply == ref_next.reply && tok3 == 0 &&
                         ref_next.reply.find("Berlin") != std::string::npos;
    std::printf("STOPTEST side prompt: %zu new tokens, stop at %.0f ms -> %.0f ms (LATENCY %.0f ms), in prompt %s; next chat message: reused %zu/%zu, RE-READ %zu tokens, first word %.0f ms, \"%s\" vs clear-cache \"%s\": %s\n",
                (size_t) side_new, t3_stop.load(), t3_ret, t3_ret - t3_stop.load(), tok3 == 0 ? "yes" : "NO",
                after_side.reused, after_side.prompt_tokens, after_side.prompt_tokens - after_side.reused, after_side.prompt_ms,
                after_side.reply.c_str(), ref_next.reply.c_str(), ok_side ? "SAME" : "DIFFERENT");

    // 8. The same as 7, done the way the app does a side job (llm.ts
    //    keepingChatState): hold the chat's sequence before the side prompt and
    //    put it back after, with and without Stop part-way through the side
    //    prompt. The next chat message must read only its own new tokens.
    struct Held { size_t reused, prompt; double first_word_ms; std::string reply; bool held, restored; size_t ckpts; };
    auto side_then_next = [&](bool stop_side) {
        Held h{};
        ctx.clearCache(false); c->clearStateCheckpoints();
        answer(ctx, prompt_c, 12);                     // the chat's reply (the same text as before: greedy)
        h.held = ctx.holdState();
        ctx.params.prompt = prompt_side;
        ctx.params.n_predict = 12;
        c->rewind(); c->initSampling(); c->loadPrompt({});
        c->beginCompletion();
        std::thread stopper4;
        if (stop_side) {
            stopper4 = std::thread([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(stop3_ms));
                c->is_interrupted = true;
            });
        }
        while (c->has_next_token && !c->is_interrupted) c->nextToken();
        if (stopper4.joinable()) stopper4.join();
        c->endCompletion();
        h.restored = h.held && ctx.restoreHeldState();
        const Run r = answer(ctx, prompt_next, 12);
        h.reused = r.reused; h.prompt = r.prompt_tokens; h.first_word_ms = r.prompt_ms; h.reply = r.reply;
        return h;
    };
    const Held held_done = side_then_next(false);
    const Held held_stop = side_then_next(true);
    const size_t new_tokens_next = prompt_next.size() > 0 ? (size_t) (held_done.prompt - prompt_c_tokens_hint(ctx, prompt_c)) : 0;
    auto ok_held = [&](const Held &h) {
        return h.held && h.restored && h.reply == ref_next.reply && h.prompt - h.reused <= new_tokens_next + 8;
    };
    for (const auto *hp : {&held_done, &held_stop}) {
        std::printf("STOPTEST held side prompt (%s): held %d restored %d; next chat message reused %zu/%zu, RE-READ %zu tokens (new ~%zu), first word %.0f ms (no hold: %.0f ms), \"%s\" vs clear-cache \"%s\": %s\n",
                    hp == &held_done ? "finished" : "stopped", hp->held, hp->restored, hp->reused, hp->prompt,
                    hp->prompt - hp->reused, new_tokens_next, hp->first_word_ms, after_side.prompt_ms,
                    hp->reply.c_str(), ref_next.reply.c_str(),
                    // The reply on its own, then the verdict (a refused hold is never a pass, but its reply must still match).
                    hp->reply == ref_next.reply ? (ok_held(*hp) ? "SAME" : "reply SAME, hold NOT USED") : "DIFFERENT");
    }

    // 9. A chat switch, done as the app's saveSession / loadSession do
    //    (JSISession.h): save the chat to a file, use the engine for another
    //    chat, load the file back, send the chat's next message.
    Held sess{};
    size_t sess_ckpt_bytes = 0;
    {
        ctx.clearCache(false); c->clearStateCheckpoints();
        answer(ctx, prompt_c, 12);
        const std::string path = "stop_latency_session.bin";
        // The engine's own session save/load, as the app's saveSession/loadSession call them.
        try { sess.held = ctx.saveSessionFile(path, -1) > 0; } catch (const std::exception &) { sess.held = false; }
        answer(ctx, prompt_side, 12);                  // another chat runs meanwhile
        try { ctx.loadSessionFile(path); sess.restored = true; } catch (const std::exception &) { sess.restored = false; }
        sess.ckpts = c->state_checkpoints.size();
        {
            std::ifstream ck(path + ".ckpt", std::ios::binary | std::ios::ate);
            sess_ckpt_bytes = ck.is_open() ? (size_t) ck.tellg() : 0;
        }
        std::remove(path.c_str()); std::remove((path + ".ckpt").c_str());
        const Run r = answer(ctx, prompt_next, 12);
        sess.reused = r.reused; sess.prompt = r.prompt_tokens; sess.first_word_ms = r.prompt_ms; sess.reply = r.reply;
    }
    std::printf("STOPTEST session save/load: saved %d loaded %d snapshots %zu; next chat message reused %zu/%zu, RE-READ %zu tokens (new ~%zu), first word %.0f ms, \"%s\" vs clear-cache \"%s\": %s\n",
                sess.held, sess.restored, sess.ckpts, sess.reused, sess.prompt, sess.prompt - sess.reused, new_tokens_next,
                sess.first_word_ms, sess.reply.c_str(), ref_next.reply.c_str(), sess.reply == ref_next.reply ? "SAME" : "DIFFERENT");
    const bool ok_sess = sess.held && sess.restored && sess.reply == ref_next.reply;
    std::printf("STOPTEST session .ckpt: %.1f MiB for a %zu-token chat\n", sess_ckpt_bytes / (1024.0 * 1024.0), prompt_c_tokens_hint(ctx, prompt_c));

    // 10. A stale .ckpt is ignored whole and the answer stays right:
    //     (a) from an older save of the same chat (the chat went on and was saved again);
    //     (b) with another model's id in its header.
    auto read_file = [](const std::string &f) { std::ifstream i(f, std::ios::binary); return std::string((std::istreambuf_iterator<char>(i)), {}); };
    auto write_file = [](const std::string &f, const std::string &d) { std::ofstream o(f, std::ios::binary | std::ios::trunc); o << d; };
    struct Stale { size_t ckpts; std::string reply; size_t reread; bool ok; };
    auto stale_case = [&](bool other_model) {
        Stale st{};
        const std::string path = "stop_latency_stale.bin";
        ctx.clearCache(false); c->clearStateCheckpoints();
        answer(ctx, prompt_c, 12);
        ctx.saveSessionFile(path, -1);
        std::string old_ckpt = read_file(path + ".ckpt");
        if (other_model) {
            if (old_ckpt.size() > 16) old_ckpt[8] ^= 0x5a;     // flip a byte of the model id
        } else {
            answer(ctx, prompt_next, 12);                    // the chat goes on ...
            ctx.saveSessionFile(path, -1);                   // ... and is saved again
        }
        write_file(path + ".ckpt", old_ckpt);                // the stale sidecar comes back
        answer(ctx, prompt_side, 12);                        // another chat meanwhile
        ctx.loadSessionFile(path);
        st.ckpts = c->state_checkpoints.size();
        std::remove(path.c_str()); std::remove((path + ".ckpt").c_str());
        const Run r = answer(ctx, prompt_next, 12);
        st.reply = r.reply; st.reread = r.prompt_tokens - r.reused;
        st.ok = st.ckpts == 0 && st.reply == ref_next.reply;
        return st;
    };
    const bool hybrid = llama_model_is_recurrent(ctx.model) || llama_model_is_hybrid(ctx.model);
    bool ok_stale = true;
    for (bool other : {false, true}) {
        const Stale st = stale_case(other);
        std::printf("STOPTEST stale .ckpt (%s): snapshots taken %zu (want 0), RE-READ %zu, \"%s\" vs clear-cache \"%s\": %s\n",
                    other ? "another model's id" : "older save of the chat", st.ckpts, st.reread,
                    st.reply.c_str(), ref_next.reply.c_str(), st.ok ? "IGNORED, SAME" : "FAIL");
        ok_stale = ok_stale && st.ok;
    }
    // A fresh .ckpt must actually be used on a hybrid model (else the sidecar does nothing).
    const bool ok_ckpt_used = !hybrid || sess.ckpts > 0;

    // 11. How the app really builds a chat (llmMessages.ts buildOAIMessages):
    //     old replies go back as content only, the reasoning cut; a tool call is
    //     plain text in the reply and its result a "[Tool Result: ...]" user
    //     message. Every turn after the first may re-read only the last reply and
    //     the new message, with the answer of a clear cache; then save -> clear ->
    //     load -> the next message, the same.
    struct Turn { std::string user; bool thinking; std::string reply_override; std::string expect; };
    auto render_as = [&](const json &m, bool thinking) { return thinking ? render_thinking(ctx, m) : render(ctx, m); };
    auto dist = [](const std::vector<float> &x, const std::vector<float> &y) {
        float m = 0; size_t ax = 0, ay = 0;
        for (size_t i = 0; i < std::min(x.size(), y.size()); i++) {
            m = std::max(m, std::fabs(x[i] - y[i]));
            if (x[i] > x[ax]) ax = i;
            if (y[i] > y[ay]) ay = i;
        }
        return std::make_pair(m, ax == ay && !x.empty() && !y.empty());
    };
    auto diverge = [](const std::string &x, const std::string &y) {
        size_t d = 0; while (d < x.size() && d < y.size() && x[d] == y[d]) d++;
        return (x == y) ? std::string("never") : std::to_string(d);
    };
    auto answer_of = [](const std::string &raw, bool thinking) {
        if (thinking && raw.find("</think>") == std::string::npos) return std::string("(thinking not finished)");
        std::string a = content_only(raw); for (auto &ch : a) if (ch == '\n') ch = '|';
        return a.substr(0, 60);
    };
    auto right = [](const std::string &ans, const std::string &expect) {
        std::string x = ans, y = expect;
        for (auto &ch : x) ch = (char) std::tolower((unsigned char) ch);
        for (auto &ch : y) ch = (char) std::tolower((unsigned char) ch);
        return x.find(y) != std::string::npos;
    };
    auto chat_case = [&](const char *label, const std::vector<Turn> &turns) {
        const std::string path = "stop_latency_chat.bin";
        json msgs = json::array({{{"role", "system"}, {"content", sys}}});
        ctx.clearCache(false); c->clearStateCheckpoints();
        bool ok = true;
        size_t n_prev = 0, right_restored = 0, right_onepass = 0, right_cold = 0, asked = 0;
        std::string last_prompt;
        for (size_t t = 0; t < turns.size(); t++) {
            const bool final_turn = t + 1 == turns.size();
            const bool think = turns[t].thinking;
            msgs.push_back({{"role", "user"}, {"content", turns[t].user}});
            const std::string prompt = render_as(msgs, think);
            const size_t n_cur = prompt_c_tokens_hint(ctx, prompt);
            if (t > 0) print_split(ctx, label, last_prompt, prompt);
            if (final_turn) {                              // the chat is switched away and back first
                ctx.saveSessionFile(path, -1);
                std::ifstream ck(path + ".ckpt", std::ios::binary | std::ios::ate);
                const double mib = ck.is_open() ? ck.tellg() / (1024.0 * 1024.0) : 0;
                ctx.clearCache(false); c->clearStateCheckpoints();
                ctx.loadSessionFile(path);
                std::printf("STOPTEST %s: saved, cleared, loaded: .ckpt %.1f MiB, snapshot at %zu\n", label, mib,
                            c->state_checkpoints.empty() ? (size_t) 0 : c->state_checkpoints.back().n_tokens());
                std::remove(path.c_str()); std::remove((path + ".ckpt").c_str());
            }
            static const int think_cap = getenv("RN_THINK_CAP") ? atoi(getenv("RN_THINK_CAP")) : 2048;
            const int max_new = think ? think_cap : 64;    // every reply finishes
            const Run r = answer(ctx, prompt, max_new);    // the chat as the app runs it (restored)
            std::string content = content_only(r.reply);
            if (think && r.reply.find("</think>") == std::string::npos) content = "I am not sure.";
            if (content.empty()) content = "I am not sure.";
            if (t > 0) {
                const auto held = ctx.holdState();
                // One pass from a clear cache: the reference. The engine snapshots this
                // read at the last message boundary P as it goes.
                ctx.clearCache(false); c->clearStateCheckpoints();
                const Run ref = answer(ctx, prompt, max_new);
                // Restore round trip: the same prompt again restores the snapshot at P and
                // decodes P..end as the reference did: identical batches, so a correct
                // restore gives a byte-identical reply and identical logits.
                const Run again = answer(ctx, prompt, max_new);
                // The same through the file: cold read -> save -> clear -> load -> same prompt.
                ctx.clearCache(false); c->clearStateCheckpoints();
                const Run ref2 = answer(ctx, prompt, max_new);
                ctx.saveSessionFile(path, -1);
                ctx.clearCache(false); c->clearStateCheckpoints();
                ctx.loadSessionFile(path);
                std::remove(path.c_str()); std::remove((path + ".ckpt").c_str());
                const Run via_file = answer(ctx, prompt, max_new);
                Run n512, n256;
                n512 = cold_read(ctx, prompt, 512, max_new);   // no restore, 512 batches as the app reads
                if (think) n256 = cold_read(ctx, prompt, 256, max_new);   // noise floor: 512 vs 256
                if (held) ctx.restoreHeldState();
                const size_t reread = r.prompt_tokens - r.reused, allowed = n_cur - n_prev + 16;
                // EXACT needs a snapshot really restored (0 < position < prompt): a clear and
                // full re-read could also reproduce the reply.
                const auto [m_rt, top_rt] = dist(again.first_logits, ref.first_logits);
                const bool round_trip = again.reply == ref.reply && m_rt == 0.0f &&
                                        again.reused > 0 && again.reused < again.prompt_tokens;
                const auto [m_ft, top_ft] = dist(via_file.first_logits, ref2.first_logits);
                const bool file_trip = via_file.reply == ref2.reply && m_ft == 0.0f &&
                                       via_file.reused > 0 && via_file.reused < via_file.prompt_tokens;
                const auto [m_r, top_r] = dist(r.first_logits, ref.first_logits);
                const std::string a_r = answer_of(r.reply, think), a_ref = answer_of(ref.reply, think);
                const bool ok_r = right(a_r, turns[t].expect), ok_ref = right(a_ref, turns[t].expect);
                const bool ok_512 = right(answer_of(n512.reply, think), turns[t].expect);
                asked++; right_restored += ok_r; right_onepass += ok_ref; right_cold += ok_512;
                std::printf("STOPTEST   %s turn %zu ROUND TRIP in memory: restored at %zu of %zu (re-read %zu), reply %s, logits max|diff| %.6f: %s | via file: restored at %zu of %zu (re-read %zu), reply %s, logits %.6f: %s\n",
                            label, t + 1, again.reused, again.prompt_tokens, again.prompt_tokens - again.reused,
                            again.reply == ref.reply ? "byte-identical" : "DIFFERENT", m_rt, round_trip ? "EXACT" : "NOT EXACT",
                            via_file.reused, via_file.prompt_tokens, via_file.prompt_tokens - via_file.reused,
                            via_file.reply == ref2.reply ? "byte-identical" : "DIFFERENT", m_ft, file_trip ? "EXACT" : "NOT EXACT");
                if (think) {
                    const auto [m_n, top_n] = dist(n512.first_logits, n256.first_logits);
                    std::printf("STOPTEST   %s turn %zu NOISE: restored chat vs one-pass: logits %.4f, top token same %d, text diverges at char %s | no-restore 512 vs 256: logits %.4f, top token same %d, text diverges at char %s\n",
                                label, t + 1, m_r, top_r, diverge(r.reply, ref.reply).c_str(), m_n, top_n, diverge(n512.reply, n256.reply).c_str());
                    std::printf("STOPTEST   %s turn %zu ANSWERS (want \"%s\"): restored \"%s\"%s | one-pass \"%s\"%s | 512 \"%s\" | 256 \"%s\"\n",
                                label, t + 1, turns[t].expect.c_str(), a_r.c_str(), ok_r ? "" : " MISS", a_ref.c_str(), ok_ref ? "" : " MISS",
                                answer_of(n512.reply, true).c_str(), answer_of(n256.reply, true).c_str());
                }
                // Thinking off: identical to clear-cache. Thinking on (triage's rule): same top
                // first token, an exact restore round trip, right at least when one-pass is right.
                const bool turn_ok = held && reread <= allowed && ((round_trip && file_trip) || !hybrid) &&
                    (think ? (top_r && (ok_r || !ok_512)) : r.reply == ref.reply);   // rule 3 baseline: cold 512 read
                ok = ok && turn_ok;
                std::printf("STOPTEST %s turn %zu%s (thinking %s): RE-READ %zu of %zu (last reply + new message %zu, allowed %zu), first word %.0f ms vs clear-cache %.0f ms, reply %s clear-cache, answer \"%s\" (%s): %s\n",
                            label, t + 1, final_turn ? " after save/clear/load" : "", think ? "on" : "off",
                            reread, r.prompt_tokens, n_cur - n_prev, allowed, r.prompt_ms, ref.prompt_ms,
                            r.reply == ref.reply ? "SAME as" : "different from", a_r.c_str(), ok_r ? "right" : "MISS",
                            turn_ok ? "PASS" : "FAIL");
            }
            if (!turns[t].reply_override.empty()) content = content + "\n" + turns[t].reply_override;
            if (!final_turn) msgs.push_back({{"role", "assistant"}, {"content", content}});
            n_prev = n_cur; last_prompt = prompt;
        }
        std::printf("STOPTEST %s SCORE: restored right %zu/%zu, cold-512 (no restore) right %zu/%zu, one-pass right %zu/%zu\n", label, right_restored, asked, right_cold, asked, right_onepass, asked);
        return ok;
    };
    bool ok_think = true;
    if ((hybrid && !getenv("RN_CASE11_OFF")) || getenv("RN_CASE11_ALL")) {  // RN_CASE11_OFF: skip the long chats (phones)
        const std::string first = notes + "\nIgnore the notes above. What is the capital of France? Answer in one word.";
        for (bool thinking : {true, false}) {
            ok_think = chat_case(thinking ? "chat, thinking on" : "chat, thinking off", {
                {first, thinking, "", "Paris"}, {"And the capital of Japan? One word.", thinking, "", "Tokyo"},
                {"And the capital of Italy? One word.", thinking, "", "Rome"},
                {"Which country's capital did I ask about first? Answer with the country, one word.", thinking, "", "France"},
                {"And the capital of Germany? One word.", thinking, "", "Berlin"}}) && ok_think;
        }
        ok_think = chat_case("chat, thinking toggled + tool call", {
            {first, true, "", "Paris"}, {"And the capital of Japan? One word.", false, "", "Tokyo"},
            {"What is 6 times 7? Use the calculator, then give the number.", true,
             "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"6*7\"}}</tool_call>", "42"},
            {"[Tool Result: calculator]\n42\n[End Tool Result]\nWhat is the result? Just the number.", false, "", "42"},
            {"Which city was the answer to my first question? One word.", true, "", "Paris"}}) && ok_think;
    }
    // Cost of the one extra snapshot a prompt: the readback the engine does
    // (seq 0, partial state) on a ~4k-token chat, timed 5 times; the extra peak
    // RAM is one buffer of that size (held snapshots stay under the budget).
    if (hybrid) {
        ctx.clearCache(false); c->clearStateCheckpoints();
        answer(ctx, prompt_c, 4);
        const size_t sz = llama_state_seq_get_size_ext(ctx.ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        std::vector<uint8_t> buf(sz);
        double best = 1e9, sum = 0;
        for (int k = 0; k < 5; k++) {
            const auto t = clk::now();
            llama_state_seq_get_data_ext(ctx.ctx, buf.data(), sz, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            const double ms = ms_since(t);
            best = std::min(best, ms); sum += ms;
        }
        std::printf("STOPTEST snapshot cost: %.1f MiB a snapshot (one a prompt), readback %.1f ms best, %.1f ms mean of 5; budget %.0f MiB, max %zu held\n",
                    sz / (1024.0 * 1024.0), best, sum / 5, c->state_cache_budget_bytes / (1024.0 * 1024.0),
                    c->state_cache_max_checkpoints);
    }

    const bool ok_in_prompt = stopped_in_prompt && ok_e && ok_side && ok_held(held_done) && ok_held(held_stop) && ok_sess && ok_stale && ok_ckpt_used && ok_think;
    const bool ok_a = again_a.reply == ref_a.reply;
    const bool ok_c = after_c.reply == ref_c.reply;
    const bool ok_paris = ref_a.reply.find("Paris") != std::string::npos;
    const bool ok_tokyo = ref_c.reply.find("Tokyo") != std::string::npos;

    std::printf("STOPTEST model=%s threads=%d prompt_tokens=%zu prompt_ms=%.0f ubatch_ms~%.0f\n",
                model.substr(model.find_last_of('/') + 1).c_str(), threads, ref_a.prompt_tokens,
                ref_a.prompt_ms, ref_a.prompt_ms * 512.0 / std::max<size_t>(1, ref_a.prompt_tokens));
    std::printf("STOPTEST stop at %.0f ms -> returned at %.0f ms: STOP LATENCY %.0f ms; stopped in prompt: %s; n_past after stop %d, memory frontier %d\n",
                t_stop_ms.load(), t_return_ms, stop_latency_ms, stopped_in_prompt ? "yes" : "NO", (int) n_past_after, (int) mem_frontier);
    std::printf("STOPTEST ask again: reused %zu/%zu, reply \"%s\" vs clear-cache \"%s\": %s\n",
                again_a.reused, again_a.prompt_tokens, again_a.reply.c_str(), ref_a.reply.c_str(), ok_a ? "SAME" : "DIFFERENT");
    std::printf("STOPTEST next question: reused %zu/%zu, reply \"%s\" vs clear-cache \"%s\": %s\n",
                after_c.reused, after_c.prompt_tokens, after_c.reply.c_str(), ref_c.reply.c_str(), ok_c ? "SAME" : "DIFFERENT");
    const bool pass = ok_in_prompt && ok_a && ok_c && ok_paris && ok_tokyo;
    std::printf("STOPTEST %s (paris %d, tokyo %d)\n", pass ? "PASS" : "FAIL", ok_paris, ok_tokyo);
    return pass ? 0 : 1;
}
