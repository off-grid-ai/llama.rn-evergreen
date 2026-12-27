#pragma once
// Whether the HMX matrix unit is used by default on a Hexagon arch, and why not where it is off.
// v73 (Snapdragon 8 Gen 2 / 7 Gen 3 class, Nord 5 SM8635): with HMX on, Qwen3.5 0.8B and LFM3 VL 2B Q4_K_M answer
// garbage (b12973 and this engine alike); with HMX off (HVX only) both answer as the CPU does, and the prompt read
// is still faster than the CPU (2.4 s vs 4.4 s on the Nord 5). GGML_HEXAGON_NHMX set by hand wins over this rule.
static inline int ggml_hexagon_hmx_default_on(int arch) { return arch != 73; }

static inline const char * ggml_hexagon_hmx_off_reason(int arch) {
    return arch == 73 ? "NPU runs without its matrix unit (HMX) on Hexagon v73: with it, answers come out wrong"
                      : "";
}
