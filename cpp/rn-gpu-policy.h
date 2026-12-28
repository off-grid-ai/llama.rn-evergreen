#pragma once
// Which Adreno GPUs may run what on OpenCL, from real runs (Test Lab and the Nord 5, 27 Dec 2026).
// Pure functions of the OpenCL device description ("QUALCOMM Adreno(TM) 830"), so a test covers them
// with no phone.

#include <cstring>
#include <string>

namespace rnllama {

// "QUALCOMM Adreno(TM) 830" -> 830. 0 when the description names no Adreno. Some drivers put the number only
// after a later "Adreno" ("QUALCOMM Adreno(TM) (OpenCL 3.0 Adreno(TM) 740)" on the S23 Ultra), so the first
// "Adreno" followed by a number counts.
inline int adreno_number(const char * desc) {
    if (desc == nullptr) return 0;
    for (const char * p = std::strstr(desc, "Adreno"); p != nullptr; p = std::strstr(p, "Adreno")) {
        p += 6;
        if (std::strncmp(p, "(TM)", 4) == 0) p += 4;
        while (*p == ' ') ++p;
        int n = 0;
        while (*p >= '0' && *p <= '9') n = n * 10 + (*p++ - '0');
        if (n != 0) return n;
    }
    return 0;
}

// Why a hybrid or recurrent model (Qwen3.5, Mamba, LFM2) must not run on this OpenCL GPU, or "" when it may.
// arch is the model's general.architecture ("lfm3"), or nullptr.
// LFM3 (any Adreno): LFM3-VL-2B Q4_K_M answers a ~460-token question wrongly at prompt lengths 459 and 461
// (465 too on the 740) on the Adreno 735 (Nord 5), 740 (S23 Ultra) and 750 (S24 Ultra), where the CPU, Qwen3.5
// and Llama are right; the error grows with the number of GPU layers, not from one layer. The 830 (S25 Ultra)
// is right at all five lengths, but hybrid models stay off its GPU for the decode bug below. Untested Adrenos
// are refused too until measured with a length sweep (one prompt length passed on 740/750 and missed this).
// Adreno 830: Qwen3.5 0.8B answers "!!!!" whenever decode continues on a filled cache (a held restore, a
// loaded session, the next turn); only a read from token 0 is right. Llama on the same phone is right,
// and Adreno 735 and 750 are right for both.
inline std::string opencl_hybrid_refusal(const char * desc, const char * arch = nullptr) {
    const int gen = adreno_number(desc);
    if (gen != 0 && arch != nullptr && std::strcmp(arch, "lfm3") == 0) {
        return "LFM3 on this GPU answers some prompts wrongly, so it runs on the CPU";
    }
    if (gen == 830) {
        return "adreno 830 hybrid decode bug: this model answers wrongly on the GPU, so it runs on the CPU";
    }
    return "";
}

// Why a hybrid model must not run on the NPU (Hexagon HTP), or "" when it may. hmx_off: this session's HTP runs
// without its matrix unit (HVX only; ggml_backend_hexagon_hmx_mode() is "off"). LFM3 on the HVX-only path answers
// the Measure question wrongly on the Nord 5 (SM8635) and its KL divergence from the CPU is 0.28-0.62; with HMX on,
// FP16 (S23 Ultra SM8550, S24 Ultra SM8650, right at all five prompt lengths 459-467) or 8-bit W8A8 on a chip
// whose HMX has no FP16 (razr plus 2024 SM8635: KLD 0.018 Q4_0, 0.020 Q4_K_M), it may run.
// hvx_q8_fixed: the running skel reports the fp32 HVX q8 activation scale (ggml_backend_hexagon_hvx_q8_scale_f32(),
// engine f2846a74f, here 834b96f7), the cause of the HVX-only error. With it LFM3 forced onto HVX has KLD 0.0055
// (S23 Ultra, was 0.60) and 0.0052 (a second v85 chip, was 4.26), so HVX-only LFM3 may run. A skel without the
// bit (older engine, or a pack whose DSP libraries predate it) is refused as before.
inline std::string npu_hybrid_refusal(const char * arch, bool hmx_off, bool hvx_q8_fixed = false) {
    if (hmx_off && !hvx_q8_fixed && arch != nullptr && std::strcmp(arch, "lfm3") == 0) {
        return "LFM3 on this NPU without its matrix unit (HMX) answers some prompts wrongly, so it runs on the CPU";
    }
    return "";
}

// What the app shows about the NPU for an HMX mode ("off", "fp16", "w8a8") and the backend's off note.
inline std::string npu_note_for(const char * hmx_mode, const char * off_note) {
    if (hmx_mode != nullptr && std::strcmp(hmx_mode, "w8a8") == 0) {
        return "NPU uses its matrix unit in 8-bit mode (this chip's HMX has no FP16)";
    }
    if (hmx_mode == nullptr || std::strcmp(hmx_mode, "off") == 0) {
        return off_note != nullptr ? off_note : "";
    }
    return "";
}

inline bool npu_hmx_off(const char * hmx_mode) {
    return hmx_mode == nullptr || std::strcmp(hmx_mode, "off") == 0;
}

// Whether holdState may keep the chat state on this OpenCL GPU: only where a held restore was seen to
// answer the next message the same as reading the history again. Untested GPUs read their history
// again (slow, never wrong).
inline bool opencl_hold_allowed(const char * desc, bool hybrid) {
    switch (adreno_number(desc)) {
        case 735: // Nord 5: Llama, Qwen3.5 0.8B, Gemma 4 E2B
        case 750: // S24 Ultra: Llama, Qwen3.5 0.8B
            return true;
        case 830: // S25 Ultra: Llama only (hybrid models do not run on its GPU at all)
            return !hybrid;
        default:
            return false;
    }
}

} // namespace rnllama
