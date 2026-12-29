"""Constants, support-truncation math, and Numba 1D direct/FFT convolution & trimming kernels."""
from __future__ import annotations

import math

import numpy as np
from numba import njit


# Optional dependency: `rocket-fft` enables `np.fft.rfft` / `np.fft.irfft` inside Numba `@njit`
# functions by binding SciPy's PocketFFT C++ implementation. If not installed, we fall back to
# `_fft_convolve_radix2_numba` (our self-contained pure-Numba Cooley-Tukey Radix-2 FFT below).
try:
    import rocket_fft as _rocket_fft  # type: ignore[import-not-found]  # noqa: F401
    HAS_ROCKET_FFT = True
except ImportError:
    HAS_ROCKET_FFT = False

# =============================================================================
# Section 1: Module Constants & Support-Truncation Math
# =============================================================================

# Tiny offset subtracted when discretizing a continuous quantile function Q(U) onto integers.
# Because integer demand D = round(Q(U)) satisfies D <= y iff Q(U) < y + 0.5 (strict inequality),
# evaluating the continuous CDF at `y + 0.5 - _LEFT_LIMIT_EPS` approximates the left limit
# P(Q(U) < y + 0.5) when Q has flat spots (atoms) at half-integers.
# Used in: `_quantiles_to_pmf_numba`.
_LEFT_LIMIT_EPS = 1e-9

# Probability threshold for trimming negligible leading/trailing bins from a PMF after convolution.
# Bins at the extreme left or right with mass <= 1e-9 are dropped and the remaining PMF is
# renormalized. Without this, convolving 10+ days would grow the support array with thousands
# of near-zero floating-point dust bins, slowing down subsequent convolutions.
# Used in: `_trim_pmf_numba`, `_random_sum_aligned_numba`, `DiscreteDistribution.__add__`.
DEFAULT_TAIL_TOL = 1e-9

# Crossover thresholds for switching from direct O(N * M) convolution to O(N log N) FFT convolution.
# Direct nested loops have zero setup cost and are faster when the product of lengths N * M <= 262,144
# (e.g. two 512-bin PMFs) or when either PMF is shorter than 256 bins. Above both thresholds,
# FFT convolution wins by 5x-49x.
# Used in: `_convolve_1d_numba`.
FFT_CONVOLVE_THRESHOLD = 262_144
FFT_MIN_SIDE = 256

# Default upper-tail probability mass `tol` cut off when building a finite support for an
# unbounded distribution (e.g. Poisson, Negative Binomial, or exponential quantile tail).
# By default, the support stops at the `1 - 1e-4` (99.99th percentile) quantile, and the
# remaining `<= 1e-4` tail probability is lumped into the last bin.
# Used in: `support_tol_for_service_level`, `DDLTCalculator`, `DiscreteDistribution.from_parametric`.
DEFAULT_SUPPORT_TOL = 1e-4

# Safety factor ensuring that the total upper-tail probability mass truncated across all `n_terms`
# daily distributions in a DDLT sum is at least 10x smaller than `1 - max_service_level`.
# Used in: `support_tol_for_service_level`.
SUPPORT_TOL_SAFETY_FACTOR = 10.0

# Hard floor on support truncation tolerance (1e-12) to prevent float64 precision exhaustion
# or astronomically large support arrays when `max_service_level` is extremely close to 1.0.
# Used in: `support_tol_for_service_level`.
MIN_SUPPORT_TOL = 1e-12

# Crossover thresholds for `_pmf_quantiles_numba` (adaptive quantile lookup):
# Building a full CDF array takes O(N) time across all N bins, whereas a single linear scan
# stops early at the answer index. Binary search only pays off when we have at least
# `QUANTILE_BSEARCH_MIN_QUERIES` (8) quantile queries on a PMF with at least
# `QUANTILE_BSEARCH_MIN_SUPPORT` (64) bins.
# Used in: `_pmf_quantiles_numba`.
QUANTILE_BSEARCH_MIN_QUERIES = 8
QUANTILE_BSEARCH_MIN_SUPPORT = 64


def support_tol_for_service_level(
    max_service_level: float | None,
    n_terms: int = 1,
    base_tol: float = DEFAULT_SUPPORT_TOL,
    safety_factor: float = SUPPORT_TOL_SAFETY_FACTOR,
) -> float:
    """
    Compute the per-day upper-tail truncation tolerance ``tol`` required so that quantiles
    up to ``max_service_level`` on a sum of ``n_terms`` distributions are not biased low.

    What it does
    ------------
    Computes::

        tol = max(MIN_SUPPORT_TOL, min(base_tol, (1 - max_service_level) / (safety_factor * n_terms)))

    Why it is needed
    ----------------
    Unbounded distributions (Poisson, NB2, exponential quantile tails) must be stored on a
    finite integer grid ``[0, K]`` where ``F(K) >= 1 - tol``. Even though we lump the tail
    mass ``P(X > K)`` into the last bin ``K`` (so ``F(x)`` is exact for ``x < K``), any
    quantile above ``1 - tol`` gets capped at ``K``. When we convolve ``n_terms`` daily
    distributions ``X_1 + ... + X_{n_terms}``, by the union bound the sum's upper tail
    can be affected at probability levels above ``1 - n_terms * tol``. Dividing the target
    tail ``1 - max_service_level`` by ``safety_factor * n_terms`` guarantees that the
    truncation point sits safely above the requested service-level quantile.

    Examples (with ``n_terms=1, safety_factor=10``):
    - ``max_service_level = 0.95``    -> ``tol = 1e-4`` (kept at ``base_tol``)
    - ``max_service_level = 0.999``   -> ``tol = 1e-4``
    - ``max_service_level = 0.9999``  -> ``tol = 1e-5``
    - ``max_service_level = 0.99999`` -> ``tol = 1e-6``

    Where it is used
    ----------------
    - :meth:`DDLTCalculator.effective_tol` (automatically tightens daily PMF supports during DDLT).
    - :meth:`DiscreteDistribution.from_parametric` (when ``max_service_level`` is passed).
    """
    if max_service_level is None or not np.isfinite(max_service_level):
        return float(base_tol)
    sl = float(max_service_level)
    if sl <= 0.0:
        return float(base_tol)
    tail = max(1.0 - sl, 0.0)
    required = tail / (float(safety_factor) * max(int(n_terms), 1))
    return float(max(min(base_tol, required), MIN_SUPPORT_TOL))


# =============================================================================
# Section 2: 1D Discrete Convolution Kernels (Direct & Radix-2 FFT)
# =============================================================================

@njit(cache=True)
def _direct_convolve_1d_numba(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Direct ``O(N * M)`` 1D discrete convolution of two PMF arrays ``a`` and ``b``.

    What it does
    ------------
    Computes ``out[k] = sum_{i+j=k} a[i] * b[j]`` for ``k = 0, ..., len(a) + len(b) - 2``,
    skipping outer-loop iterations where ``a[i] == 0``.

    Why it is needed
    ----------------
    For compact supports (e.g., daily retail demand of 0..50 units), a simple nested loop in
    compiled C/Numba has zero allocation/twiddle overhead and beats FFT convolution. Also
    exploits sparsity when ``a[i] == 0``.

    Where it is used
    ----------------
    Called by :func:`_convolve_1d_numba` when ``len(a) * len(b) <= FFT_CONVOLVE_THRESHOLD``
    or ``min(len(a), len(b)) < FFT_MIN_SIDE``.
    """
    na = len(a)
    nb = len(b)
    out = np.zeros(na + nb - 1, dtype=np.float64)
    for i in range(na):
        ai = a[i]
        if ai > 0.0:
            for j in range(nb):
                out[i + j] += ai * b[j]
    return out


@njit(cache=True)
def _inplace_fft_radix2_numba(re: np.ndarray, im: np.ndarray, inverse: bool) -> None:
    """
    In-place iterative Cooley-Tukey Radix-2 Fast Fourier Transform (FFT) on separate
    contiguous ``float64`` real (`re`) and imaginary (`im`) arrays.

    What it does
    ------------
    Computes the Discrete Fourier Transform (when ``inverse=False``):
        X[k] = sum_{n=0}^{m-1} x[n] * exp(-2*pi*i * k * n / m)
    or the Inverse Discrete Fourier Transform (when ``inverse=True``):
        x[n] = (1 / m) * sum_{k=0}^{m-1} X[k] * exp(+2*pi*i * k * n / m)
    in-place in ``O(m log m)`` time, where ``m = len(re)`` must be a power of 2.

    Algorithm step-by-step
    ----------------------
    1. **Bit-reversal permutation**: Reorders ``(re, im)`` in-place so that index ``i`` is
       swapped with the integer formed by reversing the ``log2(m)`` binary bits of ``i``.
       This puts the elements in the exact order needed for bottom-up butterfly combination.
    2. **Butterfly stages (`length = 2, 4, 8, ..., m`)**:
       - Precomputes the ``length / 2`` twiddle factors ``w[k] = exp(+-2*pi*i * k / length)``
         using a complex multiplication recurrence (requiring only **one** ``cos`` and ``sin``
         call per stage instead of ``m log m`` calls).
       - Applies the Cooley-Tukey butterfly to each block of size ``length``:
         ``u = x[u_idx]``, ``v = x[v_idx] * w[k]``, setting ``x[u_idx] = u + v`` and
         ``x[v_idx] = u - v``.
    3. **Normalization**: When ``inverse=True``, divides all entries by ``m``.

    Why it is needed
    ----------------
    Numba's standard ``@njit`` mode does not support ``np.fft`` out of the box unless the
    third-party ``rocket-fft`` package is installed. Having a self-contained, zero-dependency
    Numba FFT guarantees ``O(N log N)`` convolution on any machine out of the box. Separate
    ``re`` and ``im`` arrays avoid complex128 struct boxing overhead and enable SIMD vectorization.

    Where it is used
    ----------------
    Called by :func:`_fft_convolve_radix2_numba` (forward pass and inverse pass).
    """
    m = len(re)
    # --- Step 1: In-place bit-reversal permutation ---
    j = 0
    for i in range(1, m):
        bit = m >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]

    w_re = np.empty(m >> 1, dtype=np.float64)
    w_im = np.empty(m >> 1, dtype=np.float64)

    # --- Step 2: Bottom-up butterfly stages for sub-DFT sizes 2, 4, 8, ..., m ---
    length = 2
    while length <= m:
        half = length >> 1
        angle = (2.0 * np.pi / length) if inverse else (-2.0 * np.pi / length)
        wlen_re = np.cos(angle)
        wlen_im = np.sin(angle)
        cur_re = 1.0
        cur_im = 0.0
        # Build twiddle table w[k] = (wlen)^k via recurrence:
        for k in range(half):
            w_re[k] = cur_re
            w_im[k] = cur_im
            nxt_re = cur_re * wlen_re - cur_im * wlen_im
            cur_im = cur_re * wlen_im + cur_im * wlen_re
            cur_re = nxt_re

        # Apply Radix-2 butterflies across all blocks of width `length`:
        for i in range(0, m, length):
            for k in range(half):
                u_idx = i + k
                v_idx = u_idx + half
                # Complex multiply: v = x[v_idx] * w[k]
                vr = re[v_idx] * w_re[k] - im[v_idx] * w_im[k]
                vi = re[v_idx] * w_im[k] + im[v_idx] * w_re[k]
                ur = re[u_idx]
                ui = im[u_idx]
                re[u_idx] = ur + vr
                im[u_idx] = ui + vi
                re[v_idx] = ur - vr
                im[v_idx] = ui - vi
        length <<= 1

    # --- Step 3: 1/m scaling for the inverse DFT ---
    if inverse:
        inv_m = 1.0 / m
        for i in range(m):
            re[i] *= inv_m
            im[i] *= inv_m


@njit(cache=True)
def _fft_convolve_radix2_numba(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    ``O(N log N)`` 1D linear convolution of two real PMFs ``a`` and ``b`` using the
    "two-real-signals-in-one-complex-FFT" packing trick.

    What it does
    ------------
    Convolves ``a`` (length ``na``) and ``b`` (length ``nb``) into an output array of
    length ``out_len = na + nb - 1`` using only **two** complex FFT calls (one forward,
    one inverse) instead of three.

    Mathematical derivation of the 2-in-1 packing trick
    ---------------------------------------------------
    Because both ``a`` and ``b`` are purely real sequences, a naive complex FFT of ``a``
    alone would waste the imaginary channel. Instead, we zero-pad to the next power of two
    ``m >= na + nb - 1`` and form a single complex sequence:

        z[n] = a[n] + i * b[n]

    By linearity of the DFT, ``Z[k] = DFT(z)[k] = A[k] + i * B[k]``.
    Because ``a`` and ``b`` are real, their individual DFTs satisfy Hermitian conjugate
    symmetry: ``A[m - k] = conj(A[k])`` and ``B[m - k] = conj(B[k])``. Therefore:

        Z[k]     = (A_re[k] - B_im[k]) + i * (A_im[k] + B_re[k])
        Z[m - k] = (A_re[k] + B_im[k]) + i * (-A_im[k] + B_re[k])

    Adding and subtracting ``Z[k]`` and ``conj(Z[m - k])`` recovers ``A[k]`` and ``B[k]``
    in closed form for every frequency ``k = 0, ..., m // 2``:

        A[k] = 0.5 * (Z[k] + conj(Z[m - k]))
        B[k] = -0.5 * i * (Z[k] - conj(Z[m - k]))

    We then multiply ``C[k] = A[k] * B[k]`` in-place, set ``C[m - k] = conj(C[k])``, and
    run a single inverse FFT on ``C``. Finally, negative floating-point round-off dust
    (e.g. ``-1e-17``) is clipped to ``0.0`` since probabilities are non-negative.

    Why it is needed
    ----------------
    Cuts the number of FFT passes from 3 (``FFT(a)``, ``FFT(b)``, ``IFFT(A*B)``) to 2,
    reducing FFT convolution runtime by ~33% with zero external dependencies.

    Where it is used
    ----------------
    Bound to ``_fft_convolve_1d_numba`` when ``rocket-fft`` is not installed, and called
    by :func:`_convolve_1d_numba` for large PMF supports.
    """
    na = len(a)
    nb = len(b)
    out_len = na + nb - 1
    # Next power of 2 >= out_len (prevents circular wrap-around aliasing):
    m = 1
    while m < out_len:
        m <<= 1

    # Pack a into real part and b into imaginary part: z = a + i * b
    re = np.zeros(m, dtype=np.float64)
    im = np.zeros(m, dtype=np.float64)
    re[:na] = a
    im[:nb] = b

    # 1. Single forward FFT: Z = DFT(a + i * b)
    _inplace_fft_radix2_numba(re, im, False)

    # 2. Unpack A[k] = DFT(a) and B[k] = DFT(b) via conjugate symmetry, and compute C[k] = A[k] * B[k]:
    half_m = m >> 1
    mask = m - 1  # Since m is a power of 2, `(m - k) & (m - 1)` is `(m - k) % m`
    for k in range(half_m + 1):
        mk = (m - k) & mask
        r1 = re[k]
        i1 = im[k]
        r2 = re[mk]
        i2 = im[mk]
        # A[k] = 0.5 * (Z[k] + conj(Z[mk]))
        a_re = 0.5 * (r1 + r2)
        a_im = 0.5 * (i1 - i2)
        # B[k] = -0.5i * (Z[k] - conj(Z[mk]))
        b_re = 0.5 * (i1 + i2)
        b_im = 0.5 * (r2 - r1)
        # C[k] = A[k] * B[k]
        c_re = a_re * b_re - a_im * b_im
        c_im = a_re * b_im + a_im * b_re
        re[k] = c_re
        im[k] = c_im
        if mk != k:
            # Hermitian symmetry for the upper half of the spectrum: C[m - k] = conj(C[k])
            re[mk] = c_re
            im[mk] = -c_im

    # 3. Single inverse FFT: c = IDFT(C)
    _inplace_fft_radix2_numba(re, im, True)

    # 4. Extract valid linear convolution length and clip tiny negative round-off to 0:
    out = np.empty(out_len, dtype=np.float64)
    for i in range(out_len):
        val = re[i]
        out[i] = val if val > 0.0 else 0.0
    return out


if HAS_ROCKET_FFT:
    @njit(cache=True)
    def _fft_convolve_rocket_numba(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        ``O(N log N)`` Numba-compiled 1D real convolution powered by ``rocket-fft`` (PocketFFT).

        What it does
        ------------
        Uses ``np.fft.rfft`` and ``np.fft.irfft`` at the next power-of-two size ``m >= len(a)+len(b)-1``
        and clips any negative floating-point round-off to ``0.0``.

        Where it is used
        ----------------
        Bound to ``_fft_convolve_1d_numba`` when the optional ``rocket-fft`` extra is installed.
        """
        na = len(a)
        nb = len(b)
        out_len = na + nb - 1
        m = 1
        while m < out_len:
            m <<= 1
        fa = np.fft.rfft(a, m)
        fb = np.fft.rfft(b, m)
        conv = np.fft.irfft(fa * fb, m)
        out = np.empty(out_len, dtype=np.float64)
        for i in range(out_len):
            val = conv[i]
            out[i] = val if val > 0.0 else 0.0
        return out

    _fft_convolve_1d_numba = _fft_convolve_rocket_numba
else:
    _fft_convolve_1d_numba = _fft_convolve_radix2_numba


@njit(cache=True)
def _convolve_1d_numba(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Adaptive 1D discrete convolution of two PMFs ``a`` and ``b`` in compiled Numba code.

    What it does
    ------------
    Dispatches between :func:`_direct_convolve_1d_numba` and :func:`_fft_convolve_1d_numba`:
    - Uses direct ``O(N * M)`` loop when ``len(a) * len(b) <= 262,144`` or ``min(len(a), len(b)) < 256``.
    - Switches to ``O(N log N)`` FFT convolution when both supports are large.

    Why it is needed
    ----------------
    During DDLT propagation, early convolution steps (e.g. day 1 + day 2) often have small
    supports where direct convolution is fastest, whereas later steps or high-volume items
    (or tight ``tol`` for 99.99% service levels) produce 1,000–50,000-bin PMFs where direct
    convolution would stall. Adaptive dispatch gets the best of both worlds automatically.

    Where it is used
    ----------------
    - :func:`_random_sum_aligned_numba` (core DDLT convolution loop)
    - :meth:`DiscreteDistribution.__add__` (``d1 + d2`` operator)
    """
    na = len(a)
    nb = len(b)
    if na >= FFT_MIN_SIDE and nb >= FFT_MIN_SIDE and na * nb > FFT_CONVOLVE_THRESHOLD:
        return _fft_convolve_1d_numba(a, b)
    return _direct_convolve_1d_numba(a, b)


# =============================================================================
# Section 3: PMF Trimming, Adaptive Quantile Search, CDF Tables & CRPS Kernels
# =============================================================================

@njit(cache=True)
def _trim_pmf_numba(
    pmf: np.ndarray,
    min_val: int,
    bin_size: int,
    tail_tol: float = DEFAULT_TAIL_TOL,
) -> tuple[np.ndarray, int]:
    """
    Trim negligible leading and trailing probability bins (``<= tail_tol``) from a PMF.

    What it does
    ------------
    1. Scans from the left to find the first bin ``first`` with ``pmf[first] > tail_tol``.
    2. Scans from the right to find the last bin ``last`` with ``pmf[last] > tail_tol``.
    3. Slices ``pmf[first : last + 1]``, renormalizes so the sum is ``1.0``, and updates
       the minimum support value to ``min_val + first * bin_size``.

    Why it is needed
    ----------------
    Each convolution of two PMFs adds their support lengths (`na + nb - 1`), even when the
    extreme tails contain only ``1e-15`` probability mass. Trimming bins ``<= 1e-9`` after
    each convolution step keeps intermediate PMFs compact across long lead times without
    affecting any meaningful quantile or moment.

    Where it is used
    ----------------
    - :func:`_random_sum_aligned_numba` (before and after each convolution step, and on output)
    - :meth:`DiscreteDistribution.__add__` and :meth:`DiscreteDistribution._trim_pmf`
    """
    n = len(pmf)
    if n <= 1 or tail_tol < 0.0:
        return pmf, min_val

    first = 0
    while first < n - 1 and pmf[first] <= tail_tol:
        first += 1

    last = n - 1
    while last > first and pmf[last] <= tail_tol:
        last -= 1

    if first == 0 and last == n - 1:
        return pmf, min_val

    trimmed = pmf[first : last + 1].copy()
    s = np.sum(trimmed)
    if s > 0.0:
        trimmed /= s
    return trimmed, min_val + first * bin_size
