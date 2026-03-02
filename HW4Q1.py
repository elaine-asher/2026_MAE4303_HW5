"""
================================================================================
PROJECT — QUESTION 1
================================================================================

1. Create a Python program that simulates an industrial-scale gravel production
process where crushed rocks are sieved through a pair of screens:
- The first screen is a large aperture screen that excludes rocks above a certain size.
- The second screen has a smaller aperture.
- The product is the fraction of rocks between the screens.

Assumptions:
a) Rocks are assumed spherical.
b) Before sieving, rock diameter D follows a log-normal distribution:
      ln(D) ~ N(μ, σ)
   where μ = mean of ln(D), σ = standard deviation of ln(D).
c) After sieving, the distribution is truncated to [Dmin, Dmax] where:
      Dmin = smaller screen aperture
      Dmax = larger screen aperture

Program Requirements:
- Solicit user inputs with defaults: μ, σ, Dmin, Dmax
- Produce 11 samples, each with N=100 rocks, drawn from the truncated log-normal
- Report for each sample:
    sample mean (D̅) and sample variance (S²)
- Report across the 11 samples:
      mean and variance of the sampling mean (the 11 sample means)

NOTE / REQUIRED CHANGES FROM PROVIDED SOLUTION:
- Replace Simpson integration with scipy.integrate.quad
- Replace Secant method with scipy.optimize.fsolve
You can press shift + F10 to run this file
================================================================================
"""

# ==============================================================================
# PART 1 — Import (SciPy with NumPy)
# uses fsolve instead of Simpson method or Second method
# ==============================================================================
import numpy as np
from math import log, exp, sqrt, pi
from scipy.integrate import quad
from scipy.optimize import fsolve


# ==============================================================================
# PART 2 — Standard Log-Normal PDF
#  f(D)=1/(Dσ√2π) * exp(-(ln(D)-μ)^2/(2σ^2))
# ==============================================================================
def lognormal_pdf(D: float, mu: float, sigma: float) -> float:
    """Standard (untruncated) log-normal PDF for D > 0."""
    if D <= 0.0:
        return 0.0
    z = (log(D) - mu) / sigma
    return (1.0 / (D * sigma * sqrt(2.0 * pi))) * exp(-0.5 * z * z)


# ==============================================================================
# PART 3 — Truncation Normalization via quad
# Simpson -> quad replacement
# ==============================================================================
def trunc_normalization(mu: float, sigma: float, Dmin: float, Dmax: float) -> float:
    """
    Z = ∫_{Dmin}^{Dmax} f(D) dD  computed with quad.
    This is (F(Dmax) - F(Dmin)) in the assignment’s notation.
    """
    Z, err = quad(lambda d: lognormal_pdf(d, mu, sigma), Dmin, Dmax, limit=200)
    if not np.isfinite(Z) or Z <= 0.0:
        raise ValueError("Normalization failed. Check mu/sigma/Dmin/Dmax.")
    return float(Z)


# ==============================================================================
# PART 4 — Truncated CDF via quad
# using quad to compute probabilities
# ==============================================================================
def trunc_cdf(D: float, mu: float, sigma: float, Dmin: float, Dmax: float, Z: float) -> float:
    """
    Truncated CDF:
      F_trunc(D) = ∫_{Dmin}^{D} f(d) dd / Z   for D in [Dmin, Dmax]
    """
    if D <= Dmin:
        return 0.0
    if D >= Dmax:
        return 1.0

    I, err = quad(lambda d: lognormal_pdf(d, mu, sigma), Dmin, D, limit=200)
    val = I / Z

    # Clamp tiny numerical drift
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return float(val)


# ==============================================================================
# PART 5 — Invert truncated CDF using fsolve
# Secant -> fsolve replacement
# ==============================================================================
def inv_trunc_cdf(u: float, mu: float, sigma: float, Dmin: float, Dmax: float, Z: float) -> float:
    """
    Find D such that F_trunc(D) = u using fsolve.
    """
    u = float(np.clip(u, 1e-12, 1.0 - 1e-12))

    # Initial guess: untruncated median exp(mu) (then clamp)
    x0 = float(np.clip(exp(mu), Dmin, Dmax))

    def eqn(D_arr):
        D = float(D_arr[0])

        # guard if solver wanders outside
        if D <= Dmin:
            return np.array([0.0 - u], dtype=float)
        if D >= Dmax:
            return np.array([1.0 - u], dtype=float)

        return np.array([trunc_cdf(D, mu, sigma, Dmin, Dmax, Z) - u], dtype=float)

    sol, info, ier, msg = fsolve(eqn, x0=np.array([x0]), full_output=True, xtol=1e-10, maxfev=200)
    if ier != 1:
        raise RuntimeError(f"fsolve failed to invert CDF for u={u}: {msg}")

    D = float(sol[0])
    return float(np.clip(D, Dmin, Dmax))


# ==============================================================================
# PART 6 — Sampling from the truncated log-normal
# randomly select N rocks from truncated distribution
# ==============================================================================
def sample_trunc_lognormal(n: int, mu: float, sigma: float, Dmin: float, Dmax: float, rng: np.random.Generator):
    """
    Inverse-transform sampling:
      u ~ Uniform(0,1)
      D = F_trunc^{-1}(u) using fsolve
    """
    Z = trunc_normalization(mu, sigma, Dmin, Dmax)
    us = rng.random(n)

    out = np.empty(n, dtype=float)
    for i, u in enumerate(us):
        out[i] = inv_trunc_cdf(u, mu, sigma, Dmin, Dmax, Z)

    return out


# ==============================================================================
# PART 7 — CLI Inputs and Output
# input defaults + 11 samples + requested stats
# ==============================================================================
def read_float(prompt: str, default: float) -> float:
    s = input(f"{prompt} [{default}]: ").strip()
    return default if s == "" else float(s)


def main():
    print("\n=== QUESTION 1: Truncated Log-Normal Gravel Sieve Simulation (quad + fsolve) ===\n")

    # Suggested defaults
    mu = read_float("Enter μ (mean of ln(D))", 1.0)
    sigma = read_float("Enter σ (std dev of ln(D))", 0.50)
    Dmin = read_float("Enter Dmin (small screen aperture)", 1.0)
    Dmax = read_float("Enter Dmax (large screen aperture)", 5.0)

    # Validation
    if sigma <= 0:
        raise ValueError("σ must be > 0.")
    if Dmin <= 0 or Dmax <= 0:
        raise ValueError("Dmin and Dmax must be > 0.")
    if Dmin >= Dmax:
        raise ValueError("Must have Dmin < Dmax.")

    rng = np.random.default_rng()

    num_samples = 11
    N = 100

    sample_means = []

    print(f"\nGenerating {num_samples} samples of N={N} rocks...\n")

    for k in range(1, num_samples + 1):
        rocks = sample_trunc_lognormal(N, mu, sigma, Dmin, Dmax, rng)

        # D̅
        Dbar = float(np.mean(rocks))
        # S² (unbiased sample variance)
        S2 = float(np.var(rocks, ddof=1))

        sample_means.append(Dbar)

        print(f"Sample {k:2d}:  D̅ = {Dbar:.6f}   S² = {S2:.6f}")

    sample_means = np.array(sample_means, dtype=float)

    mean_sampling_mean = float(np.mean(sample_means))
    var_sampling_mean = float(np.var(sample_means, ddof=1))

    print("\n--- Sampling Mean Results (across the 11 sample means) ---")
    print(f"Mean of the sample means     = {mean_sampling_mean:.6f}")
    print(f"Variance of the sample means = {var_sampling_mean:.6f}")
    print("\nDone.\n")


# ==============================================================================
# PART 8 — PyCharm entry point
# Replace the default 'Hi PyCharm' template and makes Shift+F10 <3 the F120 feature
# ==============================================================================
if __name__ == "__main__":
    main()