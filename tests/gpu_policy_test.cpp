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

    // HMX: off by default under 8 MB of VTCM (Nord 5, 4 MB), with a reason; on at 8 MB and up (S23/S24 Ultra).
    const uint64_t MB = 1024ull * 1024;
    CHECK(ggml_hexagon_hmx_default_on(4 * MB) == 0);
    CHECK(std::string(ggml_hexagon_hmx_off_reason(4 * MB)).find("HMX") != std::string::npos);
    CHECK(std::string(ggml_hexagon_hmx_off_reason(4 * MB)).find("VTCM") != std::string::npos);
    CHECK(ggml_hexagon_hmx_default_on(8 * MB - 1) == 0);
    for (uint64_t v : {8 * MB, 16 * MB}) {
        CHECK(ggml_hexagon_hmx_default_on(v) == 1);
        CHECK(std::string(ggml_hexagon_hmx_off_reason(v)).empty());
    }

    std::printf(failures ? "gpu_policy_test: %d FAILED\n" : "gpu_policy_test: all passed\n", failures);
    return failures ? 1 : 0;
}
