#pragma once
#include <stdint.h>
// Whether a Hexagon session uses its HMX matrix unit by default, and why not where it is off.
// The cause: some v73 SoCs have an HMX without FP16, and the FP16 HMX kernels return garbage there (upstream issue
// #29473; draft fix #29740 probes for FP16 and adds integer HMX). Seen on SM7750 (4 MB VTCM), SM6650 (2 MB) and the
// Nord 5's SM8635 (4 MB: Qwen3.5 0.8B and LFM3 VL 2B Q4_K_M garbage, in b12973 and this engine; HVX only is right).
// There is no query for FP16 HMX yet, so the rule keys on what every such part shares: under 8 MB of VTCM. 8 MB parts
// are right with HMX and much the fastest: S23 Ultra (SM8550, v73) and S24 Ultra (SM8650, v75), prompt read 11-14x
// the CPU. Replace this with upstream's FP16 detection once it lands. GGML_HEXAGON_NHMX set by hand wins.
#define GGML_HEXAGON_HMX_MIN_VTCM (8ull * 1024 * 1024)

static inline int ggml_hexagon_hmx_default_on(uint64_t vtcm_bytes) { return vtcm_bytes >= GGML_HEXAGON_HMX_MIN_VTCM; }

static inline const char * ggml_hexagon_hmx_off_reason(uint64_t vtcm_bytes) {
    return ggml_hexagon_hmx_default_on(vtcm_bytes)
               ? ""
               : "NPU runs without its matrix unit (HMX) on this chip: its HMX has no FP16 mode (under 8 MB of VTCM) and answers wrongly with it";
}
