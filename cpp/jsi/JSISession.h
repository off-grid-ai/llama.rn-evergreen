#pragma once

#include "JSIHelpers.h"
#include "JSINativeHeaders.h"
#include <algorithm>
#include <iterator>
#include <string>
#include <vector>

namespace rnllama_jsi {

    inline json tokenizeResultJson(const rnllama::llama_rn_tokenize_result& result) {
        return json::object({
            {"tokens", result.tokens},
            {"has_media", result.has_media},
            {"bitmap_hashes", result.bitmap_hashes},
            {"chunk_pos", result.chunk_pos},
            {"chunk_pos_media", result.chunk_pos_media},
        });
    }

    inline json loadSession(rnllama::llama_rn_context* ctx, const std::string& path) {
        if (!ctx || !ctx->completion) {
            throw std::runtime_error("Context or completion not initialized");
        }
        if (ctx->slot_manager != nullptr) {
            // llama_state_load_file restores every sequence at once, which
            // would corrupt in-flight parallel slots
            throw std::runtime_error("Session load is not supported while parallel mode is enabled");
        }

        ctx->loadSessionFile(path);
        auto& embd = ctx->completion->embd;

        // Placeholders are not vocab ids - drop them from the prompt string
        std::vector<llama_token> text_tokens;
        text_tokens.reserve(embd.size());
        std::copy_if(embd.begin(), embd.end(), std::back_inserter(text_tokens),
                     [](llama_token t) { return t != LLAMA_TOKEN_NULL; });
        const std::string text = rnllama::tokens_to_str(ctx->ctx, text_tokens.cbegin(), text_tokens.cend());

        return json::object({
            {"tokens_loaded", embd.size()},
            {"prompt", text},
        });
    }

    inline int saveSession(rnllama::llama_rn_context* ctx, const std::string& path, int size) {
        if (!ctx || !ctx->completion) {
            throw std::runtime_error("Context or completion not initialized");
        }
        if (ctx->slot_manager != nullptr) {
            // The single-completion embd does not describe the parallel slots'
            // sequences; a whole-context save would be inconsistent
            throw std::runtime_error("Session save is not supported while parallel mode is enabled");
        }

        return ctx->saveSessionFile(path, size);
    }
}
