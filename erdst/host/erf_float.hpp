// SPDX-License-Identifier: GPL-2.0-or-later
//
// The error function worked out in single precision throughout, for
// the pair energies of the real-space part (see also erf_single.hpp,
// whose values are worked out in double precision and rounded: more
// accurate, and three to four times the work).
//
// For x >= 0 only. The range 0 .. 4 is cut into 16 intervals of width
// 1/4; on each the function is a polynomial of degree 5 in the distance
// from the middle of the interval (interpolation at Chebyshev points;
// error of the polynomial below 1e-8), evaluated in single precision.
// The value is the single-precision number nearest to erf(x) for about
// three arguments in four and the one next to it for the others, and
// it is 1 from 4 on.
//
// A step of the evaluation, v * t + c, is one fused operation where
// the processor has it (the build may use FMA instructions) and a
// product and a sum elsewhere. This is said to the compiler in so many
// words (muladd below): left to itself, GCC 13 was seen to fuse the
// steps in one place and not in another of the same program, and the
// two forms below must give the same bits. The values therefore depend
// on the processor the program is built for, and on nothing else.
//
// Two forms with the same values:
//   erf_float(x)                   one argument;
//   erf_float_padded(n, arg, out)  n arguments, 16 or 8 at once where
//                                  the compiler may use AVX-512 or
//                                  AVX2 (erf_float_lanes() tells how
//                                  many), for arrays with room for n
//                                  rounded up to a multiple of that.
// The second picks the coefficients of the interval of every argument
// from the table with a permutation.

#ifndef ERMOD_ERF_FLOAT_HPP
#define ERMOD_ERF_FLOAT_HPP

// Not where the source goes through the CUDA compiler: the kernels of a
// device do not use this function.
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__INTEL_COMPILER) && !defined(__NVCOMPILER) && \
    !defined(__PGI) && !defined(__CUDACC__) && !defined(ERMOD_ERF_NO_LANES)
#if defined(__AVX512F__)
#define ERMOD_ERF_FLOAT_LANES 16
#elif defined(__AVX2__)
#define ERMOD_ERF_FLOAT_LANES 8
#endif
#endif
#ifdef ERMOD_ERF_FLOAT_LANES
#include <immintrin.h>
#endif

// v * t + c as one fused operation?
#if defined(__FMA__) || defined(__AVX512F__) || defined(__ARM_FEATURE_FMA) || defined(__FP_FAST_FMAF)
#define ERMOD_ERF_FLOAT_FUSED 1
#endif

namespace ermod {

namespace erf_float_detail {
// c[j][k]: the coefficient of degree j of interval k, k/4 <= x < (k+1)/4
struct Table {
  alignas(64) float c[6][16];
};
inline constexpr Table table = {{
    // degree 0
    {1.403162e-01f, 4.041169e-01f, 6.232409e-01f, 7.840751e-01f,
     8.883882e-01f, 9.4817007e-01f, 9.7844374e-01f, 9.9199003e-01f,
     9.97346e-01f, 9.9921703e-01f, 9.997946e-01f, 9.9995214e-01f,
     9.999901e-01f, 9.999982e-01f, 9.999997e-01f, 9.9999994e-01f},
    // degree 1
    {1.1108853e+00f, 9.803528e-01f, 7.6349956e-01f, 5.2474505e-01f,
     3.1827396e-01f, 1.7035978e-01f, 8.047226e-02f, 3.354583e-02f,
     1.234082e-02f, 4.006478e-03f, 1.1478752e-03f, 2.9022834e-04f,
     6.4758715e-05f, 1.2751753e-05f, 2.215924e-06f, 3.3982334e-07f},
    // degree 2
    {-1.3885756e-01f, -3.6762545e-01f, -4.7718155e-01f, -4.591505e-01f,
     -3.5806033e-01f, -2.3424771e-01f, -1.307694e-01f, -6.289899e-02f,
     -2.6223999e-02f, -9.5149595e-03f, -3.0128637e-03f, -8.342493e-04f,
     -2.0230842e-04f, -4.3016847e-05f, -8.02722e-06f, -1.3155546e-06f},
    // degree 3
    {-3.587201e-01f, -2.3487544e-01f, -5.567374e-02f, 9.2921056e-02f,
     1.6245101e-01f, 1.579379e-01f, 1.1484146e-01f, 6.744177e-02f,
     3.3037663e-02f, 1.3730518e-02f, 4.8903334e-03f, 1.5024635e-03f,
     3.999831e-04f, 9.256885e-05f, 1.8669387e-05f, 3.2873756e-06f},
    // degree 4
    {6.817824e-02f, 1.6541363e-01f, 1.7549358e-01f, 1.12152815e-01f,
     2.8334964e-02f, -2.998296e-02f, -4.9381256e-02f, -4.2163078e-02f,
     -2.6402948e-02f, -1.3205955e-02f, -5.4669394e-03f, -1.9085362e-03f,
     -5.682209e-04f, -1.453421e-04f, -3.210336e-05f, -6.146364e-06f},
    // degree 5
    {1.0362111e-01f, 4.534746e-02f, -2.7088888e-02f, -6.678138e-02f,
     -6.1098672e-02f, -3.0638589e-02f, -2.2792881e-03f, 1.1347224e-02f,
     1.2451553e-02f, 8.360143e-03f, 4.2337757e-03f, 1.7256449e-03f,
     5.832176e-04f, 1.6617768e-04f, 4.0335086e-05f, 8.398551e-06f},
}};
}  // namespace erf_float_detail

namespace erf_float_detail {
inline float muladd(const float v, const float t, const float c) {
#ifdef ERMOD_ERF_FLOAT_FUSED
  return __builtin_fmaf(v, t, c);
#else
  return v * t + c;
#endif
}
}  // namespace erf_float_detail

inline float erf_float(const float x) {
  using erf_float_detail::muladd;
  using erf_float_detail::table;
  // the number of the interval; any within the table where the result
  // does not depend on it (from 4 on, and "not a number")
  const float y = x * 4.0f;
  int k = (y < 16.0f) ? static_cast<int>(y) : 15;
  k = (k < 0) ? 0 : k;
  // (the middle of the interval is an exact product: fused with the
  // subtraction or not, t is the same)
  const float t = x - (static_cast<float>(k) + 0.5f) * 0.25f;
  float v = table.c[5][k];
  v = muladd(v, t, table.c[4][k]);
  v = muladd(v, t, table.c[3][k]);
  v = muladd(v, t, table.c[2][k]);
  v = muladd(v, t, table.c[1][k]);
  v = muladd(v, t, table.c[0][k]);
  return !(x >= 4.0f) ? v : 1.0f;  // written so that "not a number" stays one
}

#ifdef ERMOD_ERF_FLOAT_LANES
namespace erf_float_detail {
#if ERMOD_ERF_FLOAT_LANES == 16
// erf_float of 16 arguments: the operations of the form for one
// argument in the same order
inline void erf_lanes(const float* arg, float* out) {
  const __m512 x = _mm512_loadu_ps(arg);
  __m512i k = _mm512_cvttps_epi32(x * 4.0f);
  k = _mm512_min_epi32(_mm512_max_epi32(k, _mm512_setzero_si512()), _mm512_set1_epi32(15));
  const __m512 t = x - (_mm512_cvtepi32_ps(k) + 0.5f) * 0.25f;
  __m512 v = _mm512_permutexvar_ps(k, _mm512_load_ps(table.c[5]));
  for (int j = 4; j >= 0; --j) v = _mm512_fmadd_ps(v, t, _mm512_permutexvar_ps(k, _mm512_load_ps(table.c[j])));
  v = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, _mm512_set1_ps(4.0f), _CMP_GE_OQ), v, _mm512_set1_ps(1.0f));
  _mm512_storeu_ps(out, v);
}
#else
// element k[i] of a row of the table for each of the 8 arguments: from
// its first or its second half, by the fourth bit of k
inline __m256 picked_row(const float* row, const __m256i k, const __m256 second) {
  const __m256 lower = _mm256_permutevar8x32_ps(_mm256_load_ps(row), k);
  const __m256 upper = _mm256_permutevar8x32_ps(_mm256_load_ps(row + 8), k);
  return _mm256_blendv_ps(lower, upper, second);
}
// erf_float of 8 arguments: as above
inline void erf_lanes(const float* arg, float* out) {
  const __m256 x = _mm256_loadu_ps(arg);
  __m256i k = _mm256_cvttps_epi32(x * 4.0f);
  k = _mm256_min_epi32(_mm256_max_epi32(k, _mm256_setzero_si256()), _mm256_set1_epi32(15));
  const __m256 second = _mm256_castsi256_ps(_mm256_slli_epi32(k, 28));
  const __m256 t = x - (_mm256_cvtepi32_ps(k) + 0.5f) * 0.25f;
  __m256 v = picked_row(table.c[5], k, second);
  for (int j = 4; j >= 0; --j) {
#ifdef ERMOD_ERF_FLOAT_FUSED
    v = _mm256_fmadd_ps(v, t, picked_row(table.c[j], k, second));
#else
    v = _mm256_add_ps(_mm256_mul_ps(v, t), picked_row(table.c[j], k, second));
#endif
  }
  v = _mm256_blendv_ps(v, _mm256_set1_ps(1.0f), _mm256_cmp_ps(x, _mm256_set1_ps(4.0f), _CMP_GE_OQ));
  _mm256_storeu_ps(out, v);
}
#endif
}  // namespace erf_float_detail
#endif

// How many arguments erf_float_padded takes at once
constexpr int erf_float_lanes() {
#ifdef ERMOD_ERF_FLOAT_LANES
  return ERMOD_ERF_FLOAT_LANES;
#else
  return 1;
#endif
}

// out[j] = erf_float(arg[j]) for j < n, the arrays having room for n
// rounded up to a multiple of erf_float_lanes(): the elements from n
// up to there are read (they must be set, to anything) and written
// too. arg and out may be the same array.
inline void erf_float_padded(const int n, const float* arg, float* out) {
#ifdef ERMOD_ERF_FLOAT_LANES
  for (int j = 0; j < n; j += ERMOD_ERF_FLOAT_LANES) erf_float_detail::erf_lanes(arg + j, out + j);
#else
  for (int j = 0; j < n; ++j) out[j] = erf_float(arg[j]);
#endif
}

}  // namespace ermod

#endif
