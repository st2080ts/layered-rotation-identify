#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R1 系数 6288 vs 13736 的口径定位。

不用变量投影框架：c = lambda_min(F)/rho^2 是 Fisher 阵在真值处的解析系数，
只由观测时刻二阶矩、噪声底与参数集决定，与拟合器/初值/网格无关。
用变量投影反而会把估计器的自由度混进定位。

要回答：差异落在「参数集」还是「采样窗口」？
输出：命中 6288±1% 的口径组合 + 三个反解候选（sigma / N / 窗口半宽）。
"""

import json
import numpy as np

C_BOOK = 6288.0
C_OURS = 13736.0
OUT = "/data/workspace/r1_origin_results.json"


def jacobian(t, rho, w, phi, param_set, components=2):
    """返回 (N, components, d)。"""
    psi = w * t + phi
    et = np.column_stack([-np.sin(psi), np.cos(psi)])   # 切向
    er = np.column_stack([np.cos(psi), np.sin(psi)])    # 径向
    cols = [(rho * t)[:, None] * et, rho * et]           # d/dw, d/dphi
    if param_set == 3:
        cols.append(er)                                  # d/drho
    elif param_set == 1:
        cols = cols[:1]
    J = np.stack(cols, axis=2)                           # (N,2,d)
    if components == 1:
        J = J[:, :1, :]                                 # 只取 x 分量
    return J


def coeff(t, rho, w, phi, sigma, param_set, components):
    J = jacobian(t, rho, w, phi, param_set, components)
    G = np.einsum("nip,niq->pq", J, J)
    F = G / sigma ** 2
    lam = float(np.linalg.eigvalsh(F)[0])
    return dict(c=lam / rho ** 2, lambda_min=lam,
                sigma_t2=float(np.sum(t ** 2)),
                sigma_t=float(np.sum(t)),
                d=int(J.shape[2]))


def main():
    rows = []
    windows = [(-1, 1), (0, 1), (0, 2), (-0.5, 0.5), (-0.683, 0.683),
               (0, 0.683), (-0.677, 0.677)]
    Ns = [46, 47, 51, 101, 201]
    sigmas = [0.05, 0.0739]
    for (a, b), N, sigma, ps, nc in [
        ((a, b), N, s, ps, nc)
        for (a, b) in windows for N in Ns for s in sigmas
        for ps in (1, 2, 3) for nc in (1, 2)
    ]:
        t = np.linspace(a, b, N)
        r = coeff(t, 1.0, 1.3, 0.2, sigma, ps, nc)
        rows.append(dict(window=[a, b], N=N, sigma=sigma,
                         param_set=ps, components=nc, **r,
                         hit=bool(abs(r["c"] - C_BOOK) / C_BOOK < 0.01)))

    # --- 三个反解：本文口径固定，反推书稿缺的那一个量 ---
    t_ours = np.linspace(-1, 1, 101)
    s2 = float(np.sum(t_ours ** 2))                     # 34.34
    r_ours = coeff(t_ours, 1.0, 1.3, 0.2, 0.05, 2, 2)
    inv = dict(
        c_ours=r_ours["c"], c_book=C_BOOK,
        ratio=r_ours["c"] / C_BOOK,
        sum_t2_ours=s2,
        sum_t2_implied_by_book=s2 / (r_ours["c"] / C_BOOK),
        sigma_implied=float(np.sqrt(s2 / C_BOOK)),      # 固定窗口/N，反解 sigma
        N_implied=float(3 * (C_BOOK * 0.05 ** 2)),      # 固定窗口半宽1/sigma，反解 N
        halfwidth_implied=float(np.sqrt(3 * C_BOOK * 0.05 ** 2 / 101)),
    )

    # --- 参数集敏感性：同一窗口下换参数集，看 c 是否变 ---
    sens = []
    for ps in (1, 2, 3):
        for rho in (0.4, 0.8, 1.0):
            r = coeff(t_ours, rho, 1.3, 0.2, 0.05, ps, 2)
            sens.append(dict(param_set=ps, rho=rho, c=r["c"]))

    result = dict(meta=dict(
        note="c = lambda_min(F)/rho^2；F=sigma^-2 J^T J；"
             "目标口径为单层、两参数 (omega,phi)、二维观测、rho 外部给定。",
        c_book=C_BOOK, c_ours=C_OURS),
        inverse=inv, param_sensitivity=sens,
        hits=[r for r in rows if r["hit"]],
        rows=rows)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=" * 76)
    print("R1 系数口径定位  (目标 c=6288，本文 c=%.0f)" % r_ours["c"])
    print("=" * 76)
    print("\n[分解] 比值 = %.4f = sum(t^2)_ours / sum(t^2)_book"
          % inv["ratio"])
    print("  sum(t^2): 本文 %.4f  |  书稿隐含 %.4f"
          % (inv["sum_t2_ours"], inv["sum_t2_implied_by_book"]))
    print("  反解候选:")
    print("    (a) 窗口/N 不变，sigma_book = %.4f m (本文 0.05 m)" % inv["sigma_implied"])
    print("    (b) sigma/半宽不变，N_book  ≈ %.1f 点 (本文 101)" % inv["N_implied"])
    print("    (c) N/sigma 不变，窗口半宽 a ≈ %.4f (本文 1.0)" % inv["halfwidth_implied"])

    print("\n[参数集敏感性] 同一窗口 t∈[-1,1], N=101, sigma=0.05")
    print("  %-12s %-8s %-14s" % ("参数集", "rho", "c"))
    for s in sens:
        print("  %-12s %-8.2f %-14.4g" % (s["param_set"], s["rho"], s["c"]))
    print("  -> 居中窗口下 sum(t)=0，三列两两正交；rho 入参不改变 lambda_min 主导方向")

    print("\n[命中 6288±1%% 的口径组合] 共 %d 组" % len(result["hits"]))
    for h in result["hits"][:14]:
        print("  window=%-18s N=%-4d sigma=%-7.4g ps=%d nc=%d  c=%.1f"
              % (str(h["window"]), h["N"], h["sigma"],
                 h["param_set"], h["components"], h["c"]))
    print("\n完整结果 -> %s" % OUT)


if __name__ == "__main__":
    main()
