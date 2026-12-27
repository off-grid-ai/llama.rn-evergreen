#pragma once
#include <stdint.h>
#include <string.h>
// Whether a Hexagon session uses its HMX matrix unit by default, and why not where it is off.
// The cause: some SoCs have an HMX without FP16, and the FP16 HMX kernels return garbage there (upstream issue
// #29473; draft fix #29740 probes for FP16 and adds integer HMX). The rule keys on the SoC (ro.soc.model), since
// there is no FP16 query yet:
//  - deny: SoCs whose HMX has no FP16: SM8635 (Nord 5: Qwen3.5 0.8B and LFM3 VL 2B garbage, HVX only right),
//    SM7750 and SM6650 (#29473). HMX off whatever their VTCM.
//  - allow: SoCs measured right with HMX on: SM8550 (S23 Ultra, right also with VTCM capped at 4 MB, so VTCM is
//    not the cause) and SM8650 (S24 Ultra); prompt read 11-14x the CPU. HMX on whatever their VTCM.
//  - any other SoC (or none readable): a hint, not the cause: every part known without FP16 has under 8 MB of
//    VTCM, so HMX is off under 8 MB until the SoC is measured and listed.
// Now only the fallback: the FP16 probe (htp_iface_hmx_probe, from #29740) decides wherever it runs, and a SoC
// without FP16 HMX then uses the W8A8 integer kernels. GGML_HEXAGON_NHMX set by hand wins.
#define GGML_HEXAGON_HMX_MIN_VTCM (8ull * 1024 * 1024)

static inline int ggml_hexagon_soc_in(const char * soc, const char * const * list) {
    if (soc == NULL || soc[0] == '\0') return 0;
    for (; *list != NULL; ++list) {
        if (strcmp(soc, *list) == 0) return 1;
    }
    return 0;
}

static inline int ggml_hexagon_hmx_no_fp16_soc(const char * soc) {
    static const char * const deny[] = { "SM8635", "SM7750", "SM6650", NULL };
    return ggml_hexagon_soc_in(soc, deny);
}

static inline int ggml_hexagon_hmx_fp16_soc(const char * soc) {
    static const char * const allow[] = { "SM8550", "SM8650", NULL };
    return ggml_hexagon_soc_in(soc, allow);
}

// soc: the SoC model ("SM8635"), or NULL/"" when unknown.
static inline int ggml_hexagon_hmx_default_on(const char * soc, uint64_t vtcm_bytes) {
    if (ggml_hexagon_hmx_no_fp16_soc(soc)) return 0;
    if (ggml_hexagon_hmx_fp16_soc(soc)) return 1;
    return vtcm_bytes >= GGML_HEXAGON_HMX_MIN_VTCM;
}

static inline const char * ggml_hexagon_hmx_off_reason(const char * soc, uint64_t vtcm_bytes) {
    if (ggml_hexagon_hmx_default_on(soc, vtcm_bytes)) return "";
    return ggml_hexagon_hmx_no_fp16_soc(soc)
               ? "NPU runs without its matrix unit (HMX) on this chip: its HMX has no FP16 mode and answers wrongly with it"
               : "NPU runs without its matrix unit (HMX) on this chip: it is not yet measured, and under 8 MB of VTCM it may lack the FP16 mode it needs";
}

// Whether this session's HMX uses FP16, from the FP16 probe and the SoC lists. forced: GGML_HEXAGON_HMX_FP16 set by
// hand (-1 when not set) always wins. A probe "no" is trusted (FP16 kernels would give garbage). A probe "yes" on a
// SoC known to lack FP16 HMX is overruled (*disagree set), since a wrong yes there means garbage. When the probe
// could not run, the lists decide: FP16 only on an allow-listed SoC, otherwise W8A8 integer HMX.
static inline int ggml_hexagon_hmx_fp16_decide(const char * soc, int probe_ok, int probe_fp16, int forced, int * disagree) {
    if (disagree) *disagree = 0;
    if (forced >= 0) return forced != 0;
    if (probe_ok) {
        if (probe_fp16 && ggml_hexagon_hmx_no_fp16_soc(soc)) {
            if (disagree) *disagree = 1;
            return 0;
        }
        return probe_fp16 != 0;
    }
    return ggml_hexagon_hmx_fp16_soc(soc);
}
