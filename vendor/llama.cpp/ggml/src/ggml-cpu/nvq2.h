#pragma once

// NVQ2 (Off Grid AI) CPU kernels. The codebooks (int8 [512]: 16 books x [16 c0][16 c1]) are the expert's slice of
// the weight's .scale tensor.
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVQ2_MAX_Y 16

// s[t] = dot(row vx, Q8_K row vy[t]) for t < ny <= NVQ2_MAX_Y; n = row length (multiple of 256)
void ggml_nvq2_vec_dot_multi(int n, const void * vx, const int8_t * books, const void * const * vy, int ny, float * s);

// reference decode of one row (for tests and tools)
void ggml_nvq2_dequantize_row(int n, const void * vx, const int8_t * books, float * y);

#ifdef __cplusplus
}
#endif
