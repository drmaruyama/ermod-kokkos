// SPDX-License-Identifier: GPL-2.0-or-later
//
// The error function in single precision, written so that a compiler
// can work it out for several arguments at once (no calls, no
// branches): the pair energies of the real-space part need it for
// every pair of sites within the cutoff of the Coulomb term, and the
// function of the C library, called pair by pair, took a quarter of
// the time of that part.
//
// For x >= 0 only. The value is worked out in double precision from
// polynomials (interpolation at Chebyshev points; error below 1e-12)
// and then rounded: it is the single-precision number nearest to
// erf(x) for all but a few arguments in a million, and it is exactly 0
// at 0 and 1 from 4 on. The function of the C library is off by one
// step for about two arguments in a hundred, so the two differ there.

#ifndef ERMOD_ERF_SINGLE_HPP
#define ERMOD_ERF_SINGLE_HPP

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

}  // namespace ermod

#endif
