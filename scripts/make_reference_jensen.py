#!/usr/bin/env python3
"""Independent reference values for the Katic-Jensen kernel used by wflo.

The C++ code evaluates the rotor/wake overlap with the closed-form circle-lens formula
(acos expressions).  To test that formula WITHOUT reusing it, this script integrates the
overlap numerically:

    A_overlap = integral_{-R}^{R} 2*min( sqrt(R^2-x^2), sqrt(max(0, Rw^2-(x-d)^2)) ) dx

(adaptive Gauss-Kronrod, breakpoints at the kinks), and then applies

    delta = (1 - sqrt(1-Ct)) * (D/(D+2ks))^2 * A_overlap / (pi R^2).

usage: python3 scripts/make_reference_jensen.py > tests/reference_jensen.csv
"""
import itertools
import math

import mpmath as mp

mp.mp.dps = 30


def overlap_area(R, Rw, d):
    """Numerical (tanh-sinh, 30 digits) integral of the overlap; robust at tangent points,
    where the integrand has square-root endpoint singularities."""
    R, Rw, d = mp.mpf(R), mp.mpf(Rw), mp.mpf(d)

    def f(x):
        h1 = mp.sqrt(max(mp.mpf(0), R * R - x * x))
        h2 = mp.sqrt(max(mp.mpf(0), Rw * Rw - (x - d) ** 2))
        return 2 * min(h1, h2)

    lo, hi = max(-R, d - Rw), min(R, d + Rw)
    if lo >= hi:
        return 0.0
    pts = [lo]
    if d > 0:
        xc = (d * d + R * R - Rw * Rw) / (2 * d)  # x of the circle-circle intersection chord
        if lo < xc < hi:
            pts.append(xc)
    pts.append(hi)
    return float(mp.quad(f, pts))


def delta(D, Ct, k, s, c):
    R = 0.5 * D
    Rw = R + k * s
    d = abs(c)
    area = overlap_area(R, Rw, d)
    return (1 - math.sqrt(1 - Ct)) * (D / (D + 2 * k * s)) ** 2 * area / (math.pi * R * R)


def main():
    print("D,Ct,k,s,c,delta")
    for D, Ct, k in [(126.0, 0.8, 0.05), (80.0, 0.6, 0.075), (126.0, 0.4, 0.12), (100.0, 0.9, 0.04)]:
        for sD in (1.0, 2.5, 5.0, 7.0, 12.0, 25.0):
            s = sD * D
            width = D + k * s  # |c| < width has nonzero overlap
            cs = [0.0, 0.1 * D, 0.5 * D]
            cs += [f * width for f in (0.1, 0.3, 0.5, 0.7, 0.9, 0.999, 1.0, 1.2)]
            cs += [k * s - 1e-6, k * s, k * s + 1e-6]  # full <-> partial overlap boundary (|c| = Rw - R)
            for c in sorted(set(cs)):
                for sign in (1, -1):
                    print(f"{D!r},{Ct!r},{k!r},{s!r},{sign * c!r},{delta(D, Ct, k, s, sign * c)!r}")


if __name__ == "__main__":
    main()
