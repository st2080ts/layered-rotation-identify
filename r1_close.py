#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r1_close.py -- closed form for Certificate v4, V-01a / V-01b (Section 6).

Shows that c = lambda_min(F)/rho^2 is a sampling-design quantity: the two
registered coefficients 13736 and 6288.4 are one closed form evaluated at two
time origins (Sigma t = 0 versus Sigma t = 101).  Also reproduces the origin
translation sequence and the parameter-set insensitivity check.

Run:  python3 r1_close.py
Writes: r1_close_results.json (same directory)
Requires: numpy
"""

import json
import os
import numpy as np

SIGMA = 0.05
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r1_close_results.json")


def coeff(t, rho=1.0, omega=1.3, phi=0.2, param_set=2, components=2):
    """c = lambda_min(F)/rho^2 for a single layer at the truth."""
    psi = omega * t + phi
    et = np.column_stack([-np.sin(psi), np.cos(psi)])
    er = np.column_stack([np.cos(psi), np.sin(psi)])
    cols = [(rho * t)[:, None] * et, rho * et]          # d/domega, d/dphi
    if param_set == 3:
        cols.append(rho * er)                           # + d/drho
    elif param_set == 1:
        cols = cols[:1]
    J = np.stack(cols, axis=2)
    if components == 1:
        J = J[:, :1, :]
    G = np.einsum("nip,niq->pq", J, J)
    lam = float(np.linalg.eigvalsh(G / SIGMA ** 2)[0])
    return dict(c=lam / rho ** 2, sum_t=float(np.sum(t)),
                sum_t2=float(np.sum(t ** 2)),
                G=[[float(x) for x in row] for row in G],
                d=int(J.shape[2]))


def closed_form(S0, S1, S2):
    """lambda_min of G = [[S2,S1],[S1,S0]], divided by sigma^2."""
    return (0.5 * ((S2 + S0) - np.sqrt((S2 - S0) ** 2 + 4 * S1 ** 2))) / SIGMA ** 2


def main():
    N = 101
    centred = np.linspace(-1.0, 1.0, N)
    start = np.linspace(0.0, 2.0, N)

    a = coeff(centred)
    b = coeff(start)

    # Continuous translation of the time origin t0, t in [0,2] - t0.
    translation = []
    for t0 in (-1.0, -0.5, 0.0, 0.5, 1.0):
        tt = np.linspace(0.0, 2.0, N) + t0
        translation.append(dict(t0=t0, c=coeff(tt)["c"]))

    sensitivity = []
    for ps in (1, 2, 3):
        for rho in (0.4, 0.8, 1.0):
            sensitivity.append(dict(param_set=ps, rho=rho,
                                    c=coeff(centred, rho=rho, param_set=ps)["c"]))

    result = dict(
        meta=dict(script="r1_close.py", certificate="Numerical Certificate v4",
                  section="6 / V-01a / V-01b", N=N, sigma=SIGMA,
                  note="c depends on Sigma t of the sampling window; it is a "
                       "design quantity, not a geometric constant."),
        V_01a=dict(window="t in [-1,1] (centred)", **a),
        V_01b=dict(window="t in [0,2] (arc start)", **b),
        ratio_V01a_over_V01b=a["c"] / b["c"],
        inverse_sqrt_V01b=1.0 / np.sqrt(b["c"]),
        closed_form_checks=dict(
            centred=closed_form(N, a["sum_t"], a["sum_t2"]),
            arc_start=closed_form(N, b["sum_t"], b["sum_t2"])),
        origin_translation=translation,
        parameter_set_sensitivity=sensitivity,
        parameter_set_sensitivity_identical=bool(
            len({round(x["c"], 3) for x in sensitivity}) == 1),
        disposition="This paper uses V-01a (c=13736, rho_crit=0.171 m); "
                    "the monograph keeps V-01b with the note 'origin at arc start'.")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("V-01a centred      c = %.1f   (Sigma t = %.1f, Sigma t^2 = %.2f)"
          % (a["c"], a["sum_t"], a["sum_t2"]))
    print("V-01b arc start    c = %.1f   (Sigma t = %.1f, Sigma t^2 = %.2f)"
          % (b["c"], b["sum_t"], b["sum_t2"]))
    print("ratio              = %.4f ; 1/sqrt(6288.4) = %.5f"
          % (a["c"] / b["c"], 1.0 / np.sqrt(b["c"])))
    print("closed form        = %.1f / %.1f" %
          (closed_form(N, a["sum_t"], a["sum_t2"]),
           closed_form(N, b["sum_t"], b["sum_t2"])))
    print("translation series =", [round(x["c"]) for x in translation])
    print("param-set identical =", result["parameter_set_sensitivity_identical"])
    print("-> " + OUT)


if __name__ == "__main__":
    main()
