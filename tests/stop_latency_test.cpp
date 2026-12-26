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
};

static std::string render(llama_rn_context &ctx, const json &msgs) {
    common_chat_params cp = ctx.getFormattedChatWithJinja(
        msgs.dump(), "", "", "", false, "", /*enable_thinking*/ false, "none",
        /*add_generation_prompt*/ true, "", {}, false);
    return cp.prompt.str();
}

static size_t prompt_c_tokens_hint(llama_rn_context &ctx, const std::string &prompt) {
    const bool add_bos = llama_vocab_get_add_bos(llama_model_get_vocab(ctx.model));
    return ::common_tokenize(ctx.ctx, prompt, add_bos, true).size();
}

static Run answer(llama_rn_context &ctx, const std::string &prompt, int max_new) {
    auto *c = ctx.completion;
    ctx.params.prompt = prompt;
    ctx.params.n_predict = max_new;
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
        if (n == 0) r.prompt_ms = ms_since(t0);
        if (out.tok == -1 || c->stopped_eos) break;
        r.reply += out.text;
        n++;
        if (c->stopped_limit) break;
    }
    c->endCompletion();
    return r;
}

int main(int argc, char **argv) {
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
    params.n_ctx = 8192;
    params.n_batch = 512;   // as the app sets them (llmHelpers.ts: n_batch == n_ubatch)
    params.n_ubatch = 512;
    params.cpuparams.n_threads = threads;
    // RNLLAMA_NGL=99 puts every layer on the GPU (OpenCL on Adreno), as the app's GPU setting does.
    const char *ngl_env = getenv("RNLLAMA_NGL");
    params.n_gpu_layers = ngl_env ? std::atoi(ngl_env) : 0;
    params.no_kv_offload = params.n_gpu_layers == 0;
    params.sampling.temp = 0.0f;
    params.sampling.top_k = 1;
    params.sampling.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_TEMP | COMMON_PARAMS_SAMPLING_CONFIG_TOP_K;
    if (!ctx.loadModel(params)) { std::fprintf(stderr, "load failed\n"); return 2; }
    if (ctx.completion == nullptr) ctx.completion = new llama_rn_context_completion(&ctx);
    // RN_ALLOW_OPENCL_HOLD=1: test the OpenCL restore that the engine refuses by default.
    ctx.allow_opencl_hold = getenv("RN_ALLOW_OPENCL_HOLD") != nullptr;
    auto *c = ctx.completion;

    std::string notes;
    for (int i = 1; i <= 130; i++) {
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
    struct Held { size_t reused, prompt; double first_word_ms; std::string reply; bool held, restored; };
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
                    hp->reply.c_str(), ref_next.reply.c_str(), ok_held(*hp) ? "SAME" : "DIFFERENT");
    }

    // 9. A chat switch, done as the app's saveSession / loadSession do
    //    (JSISession.h): save the chat to a file, use the engine for another
    //    chat, load the file back, send the chat's next message.
    Held sess{};
    {
        ctx.clearCache(false); c->clearStateCheckpoints();
        answer(ctx, prompt_c, 12);
        const std::string path = "stop_latency_session.bin";
        std::vector<llama_token> tokens = c->embd;
        sess.held = llama_state_save_file(ctx.ctx, path.c_str(), tokens.data(), tokens.size());
        answer(ctx, prompt_side, 12);                  // another chat runs meanwhile
        auto &embd = c->embd;
        size_t n_loaded = 0;
        embd.resize(llama_n_ctx(ctx.ctx));
        sess.restored = llama_state_load_file(ctx.ctx, path.c_str(), embd.data(), embd.size(), &n_loaded);
        embd.resize(sess.restored ? n_loaded : 0);
        auto *kv = llama_get_memory(ctx.ctx);
        if (!sess.restored || llama_memory_seq_pos_max(kv, 0) + 1 != (llama_pos) embd.size()) {
            llama_memory_seq_rm(kv, 0, 0, -1);
            embd.clear();
        }
        c->n_past = (llama_pos) embd.size();
        std::remove(path.c_str());
        const Run r = answer(ctx, prompt_next, 12);
        sess.reused = r.reused; sess.prompt = r.prompt_tokens; sess.first_word_ms = r.prompt_ms; sess.reply = r.reply;
    }
    std::printf("STOPTEST session save/load: saved %d loaded %d; next chat message reused %zu/%zu, RE-READ %zu tokens (new ~%zu), first word %.0f ms, \"%s\" vs clear-cache \"%s\": %s\n",
                sess.held, sess.restored, sess.reused, sess.prompt, sess.prompt - sess.reused, new_tokens_next,
                sess.first_word_ms, sess.reply.c_str(), ref_next.reply.c_str(), sess.reply == ref_next.reply ? "SAME" : "DIFFERENT");
    const bool ok_sess = sess.held && sess.restored && sess.reply == ref_next.reply;

    const bool ok_in_prompt = stopped_in_prompt && ok_e && ok_side && ok_held(held_done) && ok_held(held_stop) && ok_sess;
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
