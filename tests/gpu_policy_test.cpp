// Which Adreno GPUs may run hybrid models and hold chat state on OpenCL (cpp/rn-gpu-policy.h).
#include "rn-gpu-policy.h"
#include "hex-hmx-policy.h"

#include <cstdio>
#include <string>

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

int main() {
    using namespace rnllama;
    CHECK(adreno_number("QUALCOMM Adreno(TM) 830") == 830);
    CHECK(adreno_number("QUALCOMM Adreno(TM) 735 (OpenCL 3.0 Adreno(TM) 735)") == 735);
    CHECK(adreno_number("Adreno 740") == 740);
    CHECK(adreno_number("QUALCOMM Adreno(TM) (OpenCL 3.0 Adreno(TM) 740)") == 740);
    CHECK(adreno_number("QUALCOMM Adreno(TM)") == 0);
    CHECK(opencl_hybrid_refusal("QUALCOMM Adreno(TM) (OpenCL 3.0 Adreno(TM) 740)", "lfm3") != "");
    CHECK(adreno_number("Mali-G715") == 0);
    CHECK(adreno_number(nullptr) == 0);

    // Hybrid models leave the 830's GPU, with a reason the app shows; other GPUs keep them.
    CHECK(opencl_hybrid_refusal("QUALCOMM Adreno(TM) 830").find("adreno 830 hybrid decode bug") == 0);
    CHECK(opencl_hybrid_refusal("QUALCOMM Adreno(TM) 750").empty());
    CHECK(opencl_hybrid_refusal("QUALCOMM Adreno(TM) 735").empty());
    CHECK(opencl_hybrid_refusal("QUALCOMM Adreno(TM) 735", "lfm3").find("LFM3") == 0);
    CHECK(opencl_hybrid_refusal("QUALCOMM Adreno(TM) 750", "lfm3").find("LFM3") == 0);
    CHECK(opencl_hybrid_refusal("QUALCOMM Adreno(TM) 830", "lfm3").find("LFM3") == 0);
    CHECK(opencl_hybrid_refusal("QUALCOMM Adreno(TM) 735", "qwen35").empty());
    CHECK(opencl_hybrid_refusal("QUALCOMM Adreno(TM) 735", "lfm2").empty());
    CHECK(opencl_hybrid_refusal("Some other OpenCL GPU", "lfm3").empty());

    // Hold: proven GPUs only.
    CHECK(opencl_hold_allowed("QUALCOMM Adreno(TM) 735", true));
    CHECK(opencl_hold_allowed("QUALCOMM Adreno(TM) 750", true));
    CHECK(opencl_hold_allowed("QUALCOMM Adreno(TM) 830", false));
    CHECK(!opencl_hold_allowed("QUALCOMM Adreno(TM) 830", true));
    CHECK(!opencl_hold_allowed("QUALCOMM Adreno(TM) 650", false));
    CHECK(!opencl_hold_allowed("unknown", false));

    // NPU: lfm3 refused only on the HVX-only path (HMX off).
    CHECK(npu_hybrid_refusal("lfm3", true).find("LFM3") == 0);
    CHECK(npu_hybrid_refusal("lfm3", false).empty());
    CHECK(npu_hybrid_refusal("qwen35", true).empty());
    CHECK(npu_hybrid_refusal(nullptr, true).empty());
    // HMX mode from the probe: lfm3 runs with HMX in FP16 or 8-bit mode, refused only when it is off.
    CHECK(npu_hmx_off("off") && npu_hmx_off(nullptr) && !npu_hmx_off("fp16") && !npu_hmx_off("w8a8"));
    CHECK(npu_hybrid_refusal("lfm3", npu_hmx_off("w8a8")).empty());
    CHECK(npu_hybrid_refusal("lfm3", npu_hmx_off("off")).find("LFM3") == 0);
    // HVX-only LFM3: allowed once the skel reports the fp32 HVX q8 scale; an older skel (no bit) is still refused.
    CHECK(npu_hybrid_refusal("lfm3", npu_hmx_off("off"), true).empty());
    CHECK(npu_hybrid_refusal("lfm3", npu_hmx_off("off"), false).find("LFM3") == 0);
    CHECK(npu_hybrid_refusal("lfm3", npu_hmx_off(nullptr), false).find("LFM3") == 0);
    CHECK(npu_hybrid_refusal("lfm3", npu_hmx_off("fp16"), false).empty());
    CHECK(npu_hybrid_refusal("lfm3", npu_hmx_off("w8a8"), true).empty());
    CHECK(npu_hybrid_refusal("qwen35", npu_hmx_off("off"), true).empty());
    CHECK(npu_note_for("w8a8", "").find("8-bit") != std::string::npos);
    CHECK(npu_note_for("fp16", "x").empty());
    CHECK(npu_note_for("off", "why") == "why");
    CHECK(npu_note_for("off", nullptr).empty());

    // HMX fallback when the FP16 probe cannot run: by SoC first (deny: no FP16 HMX; allow: measured right),
    // then the VTCM hint for unlisted SoCs.
    const uint64_t MB = 1024ull * 1024;
    for (const char * soc : {"SM8635", "SM7750", "SM6650"}) {
        for (uint64_t v : {2 * MB, 4 * MB, 8 * MB, 16 * MB}) {
            CHECK(ggml_hexagon_hmx_default_on(soc, v) == 0);
            CHECK(std::string(ggml_hexagon_hmx_off_reason(soc, v)).find("no FP16") != std::string::npos);
        }
    }
    for (const char * soc : {"SM8550", "SM8650"}) {
        for (uint64_t v : {4 * MB, 8 * MB}) {
            CHECK(ggml_hexagon_hmx_default_on(soc, v) == 1);
            CHECK(std::string(ggml_hexagon_hmx_off_reason(soc, v)).empty());
        }
    }
    for (const char * soc : {"SM8750", "", (const char *) nullptr}) {
        CHECK(ggml_hexagon_hmx_default_on(soc, 4 * MB) == 0);
        CHECK(ggml_hexagon_hmx_default_on(soc, 8 * MB - 1) == 0);
        CHECK(std::string(ggml_hexagon_hmx_off_reason(soc, 4 * MB)).find("VTCM") != std::string::npos);
        CHECK(ggml_hexagon_hmx_default_on(soc, 8 * MB) == 1);
        CHECK(std::string(ggml_hexagon_hmx_off_reason(soc, 16 * MB)).empty());
    }

    // FP16 decision: forced wins; probe no is trusted; probe yes on a deny-listed SoC is overruled; no probe: lists.
    {
        int dis = 0;
        CHECK(ggml_hexagon_hmx_fp16_decide("SM8635", 1, 1, -1, &dis) == 0 && dis == 1);
        CHECK(ggml_hexagon_hmx_fp16_decide("SM8650", 1, 0, -1, &dis) == 0 && dis == 0);
        CHECK(ggml_hexagon_hmx_fp16_decide("SM8650", 1, 1, -1, &dis) == 1 && dis == 0);
        CHECK(ggml_hexagon_hmx_fp16_decide("SM8750", 1, 1, -1, &dis) == 1);
        CHECK(ggml_hexagon_hmx_fp16_decide("SM8750", 1, 0, -1, &dis) == 0);
        CHECK(ggml_hexagon_hmx_fp16_decide("SM8550", 0, 0, -1, &dis) == 1);
        CHECK(ggml_hexagon_hmx_fp16_decide("SM8635", 0, 0, -1, &dis) == 0);
        CHECK(ggml_hexagon_hmx_fp16_decide("SM8750", 0, 0, -1, &dis) == 0);
        CHECK(ggml_hexagon_hmx_fp16_decide((const char *) nullptr, 0, 0, -1, &dis) == 0);
        CHECK(ggml_hexagon_hmx_fp16_decide("SM8635", 1, 1, 1, &dis) == 1 && dis == 0);
        CHECK(ggml_hexagon_hmx_fp16_decide("SM8650", 1, 1, 0, &dis) == 0);
        CHECK(ggml_hexagon_hmx_fp16_decide("SM8635", 1, 0, 1, nullptr) == 1);
    }

    std::printf(failures ? "gpu_policy_test: %d FAILED\n" : "gpu_policy_test: all passed\n", failures);
    return failures ? 1 : 0;
}
