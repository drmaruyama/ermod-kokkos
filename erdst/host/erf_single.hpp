// SPDX-License-Identifier: GPL-2.0-or-later
//
// The error function in single precision for the pair energies of the
// real-space part, which need it for every pair of sites within the
// cutoff of the Coulomb term: the function of the C library, called
// pair by pair, took a quarter of the time of that part.
//
// For x >= 0 only. The value is worked out in double precision from
// polynomials (interpolation at Chebyshev points; error below 1e-12)
// and then rounded: it is the single-precision number nearest to
// erf(x) for all but a few arguments in a million, and it is exactly 0
// at 0 and 1 from 4 on. The function of the C library is off by one
// step for about two arguments in a hundred, so the two differ there.
//
// There are two forms with the same values:
//   erf_single(x)            one argument;
//   erf_single(n, arg, out)  n arguments, 8 or 4 at once where the
//                            compiler may use the instructions for it
//                            (AVX-512 or AVX2; erf_single_lanes()
//                            tells how many); erf_single_padded is
//                            the same for arrays with room to spare.
// A compiler does not turn a loop over the first form into the second
// by itself: GCC keeps the choice of the polynomial as branches, which
// the processor mispredicts for arguments in no particular order. The
// second form is therefore written out: the same operations in the
// same order on all the arguments at once, each with the coefficients
// of its own interval, which are picked from a table by the number of
// the interval. The arithmetic is written with the operators of the
// vector types of GCC and Clang, so that the compiler fuses a product
// and a sum, or does not, as it does in the first form.

#ifndef ERMOD_ERF_SINGLE_HPP
#define ERMOD_ERF_SINGLE_HPP

#include <cstring>

// How many arguments the second form takes at once. Not where the
// source goes through the CUDA compiler: the kernels of a device do
// not use this function.
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__INTEL_COMPILER) && !defined(__NVCOMPILER) && \
    !defined(__PGI) && !defined(__CUDACC__) && !defined(ERMOD_ERF_NO_LANES)
#if defined(__AVX512F__)
#define ERMOD_ERF_LANES 8
#elif defined(__AVX2__)
#define ERMOD_ERF_LANES 4
#endif
#endif
#ifdef ERMOD_ERF_LANES
#include <immintrin.h>
#endif

namespace ermod {

namespace erf_single_detail {
inline constexpr double coef[4][13] = {
    // 0 <= x < 1: erf(x) = x * P(2 x^2 - 1)
    {9.65468738669867377e-01, -1.40536089022718580e-01, 1.98524966889857928e-02,
     -2.28548556112568918e-03, 2.17517156030817469e-04, -1.75371695296701126e-05,
     1.22338276819792997e-06, -7.51155037483782054e-08, 4.11574937108567731e-09,
     -2.03707175201549139e-10, 9.21287274389633814e-12, -3.13284085749623614e-13, 0.0},
    // 1 <= x < 2: erf(x) = P(2 (x - 1) - 1)
    {9.66105146475310872e-01, 5.94651446047200632e-02, -4.45988584563598439e-02,
     1.73440007103911192e-02, -2.78742872370645392e-03, -4.64573030471669539e-04,
     3.01971998919546472e-04, -3.70496624086718093e-05, -9.23114309170030497e-06,
     3.33043790137888257e-06, -8.74862519089819366e-08, -1.17026060567894362e-07,
     1.63197009370661904e-08},
    // 2 <= x < 3: erf(x) = P(2 (x - 2) - 1)
    {9.99593047982555105e-01, 1.08914211355756459e-03, -1.36142764402895160e-03,
     1.04376123909807493e-03, -5.38898440720807291e-04, 1.91166767372066490e-04,
     -4.37264221476160321e-05, 4.23883537112735697e-06, 1.01828815274416192e-06,
     -4.90957195132829999e-07, 7.68818854654593147e-08, 4.24370094566403382e-09,
     -3.38472387315571921e-09},
    // 3 <= x < 4: erf(x) = P(2 (x - 3) - 1)
    {9.99999256901627942e-01, 2.69971350638620916e-06, -4.72449844609978124e-06,
     5.28693542195776959e-06, -4.23236271351784891e-06, 2.56616021206235324e-06,
     -1.21475758544183524e-06, 4.54540369660389668e-07, -1.33812038412907240e-07,
     3.00936785216314775e-08, -4.55382717218915643e-09, 9.66915733315562211e-11,
     1.25854257682665806e-10},
};
}  // namespace erf_single_detail

inline float erf_single(const float xf) {
  using erf_single_detail::coef;
  const double x = xf;
  // the variable of each polynomial, in -1 .. 1 on its interval
  const double t0 = 2.0 * (x * x) - 1.0;
  const double t1 = 2.0 * (x - 1.0) - 1.0;
  const double t2 = 2.0 * (x - 2.0) - 1.0;
  const double t3 = 2.0 * (x - 3.0) - 1.0;
  double v0 = coef[0][11], v1 = coef[1][12], v2 = coef[2][12], v3 = coef[3][12];
  for (int j = 10; j >= 0; --j) v0 = v0 * t0 + coef[0][j];
  for (int j = 11; j >= 0; --j) {
    v1 = v1 * t1 + coef[1][j];
    v2 = v2 * t2 + coef[2][j];
    v3 = v3 * t3 + coef[3][j];
  }
  v0 = v0 * x;
  double v = (x < 1.0) ? v0 : (x < 2.0) ? v1 : (x < 3.0) ? v2 : v3;
  v = !(x >= 4.0) ? v : 1.0;  // written so that "not a number" stays one
  return static_cast<float>(v);
}

#ifdef ERMOD_ERF_LANES
namespace erf_single_detail {
// The coefficients by degree: c[j][k] = coef[k][j] for interval k
// (twice, to fill a row of 8). The polynomial of the first interval
// has one coefficient less; with 0 in its place the first step of the
// evaluation below, 0 * t + coef[0][11], gives coef[0][11] exactly.
struct ByDegree {
  alignas(64) double c[13][8];
  alignas(64) double number[8];
};
constexpr ByDegree by_degree_table() {
  ByDegree t{};
  for (int j = 0; j < 13; ++j)
    for (int k = 0; k < 8; ++k) t.c[j][k] = coef[k % 4][j];
  for (int k = 0; k < 8; ++k) t.number[k] = static_cast<double>(k % 4);
  return t;
}
inline constexpr ByDegree by_degree = by_degree_table();

#if ERMOD_ERF_LANES == 8
// erf_single of 8 arguments
inline void erf_lanes(const float* arg, float* out) {
  typedef long long lanes_i __attribute__((vector_size(64)));
  const __m512d x = _mm512_cvtps_pd(_mm256_loadu_ps(arg));
  // the number of the interval, 0 .. 3 (3 from 4 on and for "not a
  // number" 0: of no importance, see the end)
  const lanes_i ge1 = (lanes_i)(x >= 1.0), ge2 = (lanes_i)(x >= 2.0), ge3 = (lanes_i)(x >= 3.0);
  const __m512i k = (__m512i)(-(ge1 + ge2 + ge3));
  const __m512d kd = _mm512_permutexvar_pd(k, _mm512_load_pd(by_degree.number));
  // the variable of the polynomial, in -1 .. 1 on the interval
  const __mmask8 first = _mm512_cmp_pd_mask(x, _mm512_set1_pd(1.0), _CMP_LT_OQ);
  const __m512d t_first = 2.0 * (x * x) - 1.0;
  const __m512d t_other = 2.0 * (x - kd) - 1.0;
  const __m512d t = _mm512_mask_blend_pd(first, t_other, t_first);
  __m512d v = _mm512_permutexvar_pd(k, _mm512_load_pd(by_degree.c[12]));
  for (int j = 11; j >= 0; --j) v = v * t + _mm512_permutexvar_pd(k, _mm512_load_pd(by_degree.c[j]));
  v = _mm512_mask_blend_pd(first, v, v * x);
  // 1 from 4 on; "not a number" is not >= 4 and stays one
  v = _mm512_mask_blend_pd(_mm512_cmp_pd_mask(x, _mm512_set1_pd(4.0), _CMP_GE_OQ), v, _mm512_set1_pd(1.0));
  _mm256_storeu_ps(out, _mm512_cvtpd_ps(v));
}
#else
// element k[i] of a row of the table, for each of the 4 arguments:
// "pairs" holds the numbers of its two halves
inline __m256d picked_row(const double* row, const __m256i pairs) {
  return _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(_mm256_load_pd(row)), pairs));
}

// erf_single of 4 arguments: as above
inline void erf_lanes(const float* arg, float* out) {
  typedef long long lanes_i __attribute__((vector_size(32)));
  const __m256d x = _mm256_cvtps_pd(_mm_loadu_ps(arg));
  const lanes_i ge1 = (lanes_i)(x >= 1.0), ge2 = (lanes_i)(x >= 2.0), ge3 = (lanes_i)(x >= 3.0);
  const lanes_i k = -(ge1 + ge2 + ge3);
  const __m256i pairs = (__m256i)((k + k) | ((k + k + 1) << 32));
  const __m256d kd = picked_row(by_degree.number, pairs);
  const __m256d first = _mm256_cmp_pd(x, _mm256_set1_pd(1.0), _CMP_LT_OQ);
  const __m256d t_first = 2.0 * (x * x) - 1.0;
  const __m256d t_other = 2.0 * (x - kd) - 1.0;
  const __m256d t = _mm256_blendv_pd(t_other, t_first, first);
  __m256d v = picked_row(by_degree.c[12], pairs);
  for (int j = 11; j >= 0; --j) v = v * t + picked_row(by_degree.c[j], pairs);
  v = _mm256_blendv_pd(v, v * x, first);
  v = _mm256_blendv_pd(v, _mm256_set1_pd(1.0), _mm256_cmp_pd(x, _mm256_set1_pd(4.0), _CMP_GE_OQ));
  _mm_storeu_ps(out, _mm256_cvtpd_ps(v));
}
#endif
}  // namespace erf_single_detail
#endif

// How many arguments erf_single(n, arg, out) takes at once
constexpr int erf_single_lanes() {
#ifdef ERMOD_ERF_LANES
  return ERMOD_ERF_LANES;
#else
  return 1;
#endif
}

// out[j] = erf_single(arg[j]) for j < n. arg and out may be the same
// array.
inline void erf_single(const int n, const float* arg, float* out) {
#ifdef ERMOD_ERF_LANES
  const int lanes = ERMOD_ERF_LANES;
  int j = 0;
  for (; j + lanes <= n; j += lanes) erf_single_detail::erf_lanes(arg + j, out + j);
  if (j < n) {
    // the rest, filled up with zeros, the same way
    float a[ERMOD_ERF_LANES] = {}, o[ERMOD_ERF_LANES];
    std::memcpy(a, arg + j, static_cast<std::size_t>(n - j) * sizeof(float));
    erf_single_detail::erf_lanes(a, o);
    std::memcpy(out + j, o, static_cast<std::size_t>(n - j) * sizeof(float));
  }
#else
  for (int j = 0; j < n; ++j) out[j] = erf_single(arg[j]);
#endif
}

// The same for arrays with room for n rounded up to a multiple of
// erf_single_lanes(): the elements from n up to there are read (they
// must be set, to anything) and written too, which saves the copying
// of the rest. For the short arrays of a small solute.
inline void erf_single_padded(const int n, const float* arg, float* out) {
#ifdef ERMOD_ERF_LANES
  for (int j = 0; j < n; j += ERMOD_ERF_LANES) erf_single_detail::erf_lanes(arg + j, out + j);
#else
  for (int j = 0; j < n; ++j) out[j] = erf_single(arg[j]);
#endif
}

}  // namespace ermod

#endif
