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

    // Hold: proven GPUs only.
    CHECK(opencl_hold_allowed("QUALCOMM Adreno(TM) 735", true));
    CHECK(opencl_hold_allowed("QUALCOMM Adreno(TM) 750", true));
    CHECK(opencl_hold_allowed("QUALCOMM Adreno(TM) 830", false));
    CHECK(!opencl_hold_allowed("QUALCOMM Adreno(TM) 830", true));
    CHECK(!opencl_hold_allowed("QUALCOMM Adreno(TM) 650", false));
    CHECK(!opencl_hold_allowed("unknown", false));

    // HMX: off by default on Hexagon v73 only (wrong answers there), with a reason; on for v75 and later.
    CHECK(ggml_hexagon_hmx_default_on(73) == 0);
    CHECK(std::string(ggml_hexagon_hmx_off_reason(73)).find("HMX") != std::string::npos);
    CHECK(std::string(ggml_hexagon_hmx_off_reason(73)).find("v73") != std::string::npos);
    for (int arch : {75, 79, 81, 85}) {
        CHECK(ggml_hexagon_hmx_default_on(arch) == 1);
        CHECK(std::string(ggml_hexagon_hmx_off_reason(arch)).empty());
    }

    std::printf(failures ? "gpu_policy_test: %d FAILED\n" : "gpu_policy_test: all passed\n", failures);
    return failures ? 1 : 0;
}
