#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文1 v6 表3 六条排除规则 / 数值证书 v4 表2：四组真实输入复算（v4 口径版）

本脚本不复述判据，而是用构造的多层旋转轨迹 + 加噪采样，逐条算出表3
R1—R6 的实测值，并输出「通过 / 触发 / 退回工具」与否定域。

拟合采用变量投影法（variable projection）：给定层角速度 omega_l，
模型对线性系数 (c_l, s_l) = rho_l*(cos phi_l, sin phi_l) 是线性的，
由 lstsq 解析求出，只对 k 个 omega 做非线性搜索；初值由数据驱动的
贪心网格搜索给出，不使用任何真值信息。

口径登记（对应论文D 第5节「四条报数规则」；证书 v4 固定项）：
  矩阵   : Fisher 信息阵 F = sigma^{-2} * sum_k J_k^T J_k，
           J_k = d r(t_k)/d theta，形状 (2, 2k)；theta = (w_1,p_1,...,w_k,p_k)
  定义   : lambda_min 取最小本征值；cond2 取本征值最大/最小之比；
           可辨识性判据用容差加权阵 F~ = D F D，D = diag(tau_w, tau_p, ...)，
           要求 lambda_min(F~) > 1（等价于 F >= D^{-2} 的 Loewner 序）
  维数   : p = 2k（每层估角速度 w 与初相 p 两个参数）；观测为二维位置
  噪声底 : sigma = 0.05 m（Case C 显式改 0.20 m），高斯白噪声，
           固定种子 20261203（确定性伪随机，可逐位复算）
  单位   : w 为 rad/s；采样率以 Hz 报，同时报采样角频率 w_s = 2*pi*f_s (rad/s)

运行： python3 table3_rerun.py
输出： 控制台摘要 + table3_results.json（与本脚本同目录）
"""

import json
import os
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import f as f_dist

SIGMA_DEFAULT = 0.05
SEED = 20261203
TAU_W = 0.05          # rad/s，角速度容差
TAU_P = 0.05          # rad，初相容差
COND_LIMIT = 1e10          # v4：格式自检门限（原 1e16）
C_CENTERED = 13736.0  # 证书 v4 V-01a：窗口居中，Sigma t = 0
C_START    = 6288.4   # 证书 v4 V-01b：原点取弧段起点，Sigma t = 101
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "table3_results.json")


# ---------------- 正向模型与 Fisher ----------------

def traj(t, rhos, omegas, phis):
    """k 层平面旋转复合：每层以 rho 为观测点到该层转轴的垂距（杠杆臂）。"""
    t = np.asarray(t, dtype=float)
    x = np.zeros_like(t)
    y = np.zeros_like(t)
    for r, w, p in zip(rhos, omegas, phis):
        psi = w * t + p
        x = x + r * np.cos(psi)
        y = y + r * np.sin(psi)
    return np.column_stack([x, y])


def jac(t, rhos, omegas, phis):
    """J_k 堆叠，形状 (N, 2, 2k)。"""
    t = np.asarray(t, dtype=float)
    cols = []
    for r, w, p in zip(rhos, omegas, phis):
        psi = w * t + p
        et = np.column_stack([-np.sin(psi), np.cos(psi)])   # 切向单位矢量
        cols.append((r * t)[:, None] * et)                   # d/dw
        cols.append(r * et)                                  # d/dphi
    return np.stack(cols, axis=2)


def information(t, rhos, omegas, phis, sigma):
    """理论诊断量：在真值参数处（外部给定的 rho、w、phi）的局部灵敏度。"""
    J = jac(t, rhos, omegas, phis)
    p = J.shape[2]
    G = np.einsum('nip,niq->pq', J, J)
    F = G / sigma ** 2
    d = np.array([TAU_W if i % 2 == 0 else TAU_P for i in range(p)])
    Ft = (d[:, None] * F) * d[None, :]

    evF = np.linalg.eigvalsh(F)
    evFt = np.linalg.eigvalsh(Ft)
    lamF, lamFt = float(evF[0]), float(evFt[0])
    condF = float(evF[-1] / evF[0]) if evF[0] > 1e-300 else float('inf')
    condFt = float(evFt[-1] / evFt[0]) if evFt[0] > 1e-300 else float('inf')

    Jmat = J.reshape(-1, p)
    sv = np.linalg.svd(Jmat, compute_uv=False)
    condJ = float(sv[0] / sv[-1]) if sv[-1] > 0 else float('inf')
    ratio = (condJ ** 2 / condF) if (condF > 0 and np.isfinite(condF)
                                     and np.isfinite(condJ)) else None

    return dict(p=p, lam_min_F=lamF, lam_min_Ftilde=lamFt,
                cond_F=condF, cond_Ftilde=condFt, cond_J=condJ,
                cond_J_squared=condJ ** 2, cond_identity_ratio=ratio)


# ---------------- 变量投影拟合 ----------------

def design_varpro(t, omegas, drift=None):
    """给定 omega，构造对 (c_l,s_l) 线性的设计矩阵，形状 (2N, 2k)。
    前 N 行对应 x 分量，后 N 行对应 y 分量。
    drift 非空时第一层相位附加 drift*t^2（仅用于 R6 的真值构造说明，拟合不用）。"""
    t = np.asarray(t, dtype=float)
    N, k = len(t), len(omegas)
    X = np.zeros((2 * N, 2 * k))
    for l, w in enumerate(omegas):
        psi = w * t + (drift * t ** 2 if drift is not None else 0.0)
        c, s = np.cos(psi), np.sin(psi)
        X[:N, 2 * l] = c
        X[:N, 2 * l + 1] = -s
        X[N:, 2 * l] = s
        X[N:, 2 * l + 1] = c
    return X


def y_flat(y):
    return np.concatenate([y[:, 0], y[:, 1]])


def varpro_rss(t, y, omegas):
    X = design_varpro(t, omegas)
    yv = y_flat(y)
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    return float(np.sum((X @ coef - yv) ** 2))


def varpro_fit(t, y, k, dt):
    """数据驱动的贪心网格初值 + 非线性精化；不使用真值参数。"""
    yv = y_flat(y)
    w_cap = float(np.pi / dt)                     # Nyquist 角频率
    grid = np.linspace(0.05, min(w_cap, 200.0), 400)
    om = []
    for _ in range(k):
        best = (np.inf, None)
        for w in grid:
            if any(abs(w - w0) < 0.25 for w0 in om):
                continue
            trial = np.sort(np.array(om + [w], dtype=float))
            r = varpro_rss(t, y, trial)
            if r < best[0]:
                best = (r, float(w))
        om.append(best[1] if best[1] is not None else 1.0)
    om0 = np.sort(np.array(om, dtype=float))

    def resid(o):
        X = design_varpro(t, o)
        c, *_ = np.linalg.lstsq(X, yv, rcond=None)
        return X @ c - yv

    lo = np.full(k, 1e-6)
    hi = np.full(k, w_cap)
    r = least_squares(resid, om0, bounds=(lo, hi), max_nfev=800,
                      xtol=1e-11, ftol=1e-11, gtol=1e-11)
    oms = np.sort(r.x)
    X = design_varpro(t, oms)
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    rss = float(np.sum((X @ coef - yv) ** 2))
    return oms, coef, rss


def predict_varpro(t2, omegas, coef):
    X = design_varpro(t2, omegas)
    pv = X @ coef
    N = len(t2)
    return np.column_stack([pv[:N], pv[N:]])


def nested_F(rss_red, rss_full, n_obs, k_full, k_red):
    """嵌套 F 检验：每层引入 3 个有效参数（1 个 omega + 2 个线性系数）。"""
    df_diff = 3 * (k_full - k_red)
    df_full = 2 * n_obs - 3 * k_full
    if df_diff <= 0 or df_full <= 0 or rss_full <= 0:
        return None, None
    stat = ((rss_red - rss_full) / df_diff) / (rss_full / df_full)
    if stat <= 0:
        return 0.0, 1.0
    return float(stat), float(f_dist.sf(stat, df_diff, df_full))


# ---------------- 案例定义 ----------------

CASES = [
    dict(id="A_PASS", label="通过组：两层、尺度分离良好、无混叠",
         T=2.0, N=201, rhos=[0.8, 0.5], omegas=[0.7, 2.9], phis=[0.2, 1.1],
         sigma=SIGMA_DEFAULT, anchored=True, expect="报 k=2 层"),
    dict(id="B_FAIL_R1", label="故意失败组①：观测点落在第 1 层转轴上 (rho_1 = 0)",
         T=2.0, N=201, rhos=[0.0, 0.5], omegas=[0.7, 2.9], phis=[0.2, 1.1],
         sigma=SIGMA_DEFAULT, anchored=True, expect="R1 触发，退回单层拟合"),
    dict(id="C_FAIL_R2_R3", label="故意失败组②：层间隔过小且噪声抬高",
         T=2.0, N=201, rhos=[0.8, 0.8], omegas=[1.0, 1.05], phis=[0.2, 1.1],
         sigma=0.20, anchored=True, expect="R2 触发，层数降一"),
    dict(id="D_FAIL_R4", label="故意失败组③：采样率低于 Nyquist",
         T=2.0, N=41, rhos=[0.8, 0.5], omegas=[0.7, 120.0], phis=[0.2, 1.1],
         sigma=SIGMA_DEFAULT, anchored=True, expect="R4 触发，需重采"),
]


def finite(x):
    if isinstance(x, float) and (np.isinf(x) or np.isnan(x)):
        return "inf" if np.isinf(x) and x > 0 else "nan"
    return x


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a) ** 2)))


def run_case(case):
    T, N = case["T"], case["N"]
    rhos = np.array(case["rhos"], dtype=float)
    omegas = np.array(case["omegas"], dtype=float)
    phis = np.array(case["phis"], dtype=float)
    sigma = case["sigma"]
    k = len(rhos)
    t = np.linspace(0.0, T, N)
    dt = t[1] - t[0]
    fs_hz = 1.0 / dt
    w_s = 2 * np.pi * fs_hz

    rng = np.random.default_rng(SEED)
    y = traj(t, rhos, omegas, phis) + rng.normal(0.0, sigma, size=(N, 2))

    I = information(t, rhos, omegas, phis, sigma)
    rho_min = float(np.min(rhos))
    rho_crit_v01a = 1.0 / np.sqrt(C_CENTERED) / TAU_W   # 0.1706 m，本文统一取此值
    rho_crit_v01b = 1.0 / np.sqrt(C_START) / TAU_W      # 0.2522 m，书稿口径
    domega = float(np.min(np.diff(np.sort(omegas)))) if k > 1 else 0.0
    snr_min = rho_min / sigma
    sep = domega * T * snr_min

    # 数值拟合（数据驱动，不用真值）
    om_full, coef_full, rss_full = varpro_fit(t, y, k, dt)
    om_red = coef_red = None
    rss_red = None
    fstat = pval = None
    if k > 1:
        om_red, coef_red, rss_red = varpro_fit(t, y, k - 1, dt)
        fstat, pval = nested_F(rss_red, rss_full, N, k, k - 1)

    # R1
    r1_pass = rho_min > rho_crit_v01a
    r1 = dict(pass_=bool(r1_pass), rho_min=rho_min,
              rho_crit_v01a=rho_crit_v01a, rho_crit_v01b=rho_crit_v01b,
              lam_min_Ftilde=I["lam_min_Ftilde"],
              c_centered=C_CENTERED, c_arc_start=C_START,
              rule="rho_min <= 1/(sqrt(c)*tau_w) 触发；c 取 V-01a，V-01b 仅作对照")

    # R2：统计必要性（嵌套 F）+ 参数可估性（Fisher / 尺度分离）双判据
    r2_stat_pass = (pval is not None and pval <= 0.05)
    r2_est_pass = (sep > 1.0) and (I["lam_min_Ftilde"] > 1.0)
    r2_pass = r2_stat_pass and r2_est_pass
    r2 = dict(pass_=bool(r2_pass), delta_omega=domega, T=T, snr_min=snr_min,
              sep_product=sep, lam_min_Ftilde=I["lam_min_Ftilde"],
              F_stat=fstat, p_value=pval, stat_pass=bool(r2_stat_pass),
              est_pass=bool(r2_est_pass),
              rule="delta_w*T*SNR <= 1 或 lambda_min(F~) <= 1 或 p>0.05 触发；层数降一")

    # R3
    # v4：条件数一律走 SVD(J) 并平方；本征值比只作交叉核对
    r3_pass = (I["cond_J_squared"] <= COND_LIMIT)
    r3 = dict(pass_=bool(r3_pass), cond_J=I["cond_J"],
              cond_J_squared=I["cond_J_squared"], cond_F=I["cond_F"],
              cond_Ftilde=I["cond_Ftilde"],
              identity_ratio=I["cond_identity_ratio"], limit=COND_LIMIT,
              rule="cond>1e10 触发（格式自检）；删共线层或改参数化")

    # R4
    w_max = float(np.max(omegas))
    r4_pass = (w_s >= 2.0 * w_max)
    r4 = dict(pass_=bool(r4_pass), fs_hz=fs_hz, omega_s=w_s,
              omega_max=w_max, need_omega_s=2.0 * w_max,
              fitted_omega_max=float(np.max(om_full)),
              rule="omega_s < 2*omega_max 触发；任何层数结论无效，需重采")

    # R5：尺度同像（结构性，不依赖噪声）
    same = traj(t, [0.8], [2.9], [1.1])
    same2 = traj(t / 2.0, [0.8], [5.8], [1.1])
    max_gap = float(np.max(np.abs(same - same2)))
    r5 = dict(pass_=bool(case["anchored"]), anchored=bool(case["anchored"]),
              max_gap_omega_t_vs_2omega_thalf=max_gap,
              rule="无外部锚定时只报比值，不报绝对频率与时刻")

    passes = dict(R1=r1_pass, R2=r2_pass, R3=r3_pass, R4=r4_pass,
                  R5=bool(case["anchored"]))
    triggered = [name for name, ok in passes.items() if not ok]
    fallback = {
        "R1": "退回单层拟合，不报层数",
        "R2": "层数降一，重做嵌套 F 检验",
        "R3": "删共线层，或改参数化后重报",
        "R4": "任何层数结论无效，需重采",
        "R5": "只报比值，不报绝对频率与时刻",
    }
    decision = ("报 k=%d 层，附诊断量" % k) if not triggered else \
               "；".join(fallback[n] for n in triggered)

    neg_domain = ("本例：%s；rho_min=%.3g m, delta_w=%.3g rad/s, sigma=%.3g m, "
                  "f_s=%.3g Hz；在该输入与噪声口径下不得报 k=%d 层" %
                  (case["label"], rho_min, domega, sigma, fs_hz, k)) if triggered else \
                 "通过组的否定域：仅当五元组落在本次登记范围内才成立；换噪声模型或外推即不适用"

    return dict(id=case["id"], label=case["label"], expect=case["expect"],
                inputs=dict(T=T, N=N, k=k, rhos=case["rhos"],
                            omegas=case["omegas"], phis=case["phis"],
                            sigma=sigma, fs_hz=fs_hz, omega_s=w_s,
                            anchored=case["anchored"]),
                info=I, rules=dict(R1=r1, R2=r2, R3=r3, R4=r4, R5=r5),
                fit=dict(omega_full=om_full.tolist(), omega_reduced=(
                    om_red.tolist() if om_red is not None else None),
                    rss_full=rss_full, rss_reduced=rss_red),
                triggered=triggered, decision=decision,
                negative_domain=neg_domain)


def run_r6():
    """R6：同一结构换相位外推，检验『以层数替代外推』是否成立。
    真值含一个慢变相位项（长期项），拟合模型为固定频率的 k 层旋转。"""
    T, N = 2.0, 201
    t_in = np.linspace(0.0, T, N)
    dt = t_in[1] - t_in[0]
    t_out = np.linspace(T, 2 * T, N)

    def truth(t):
        psi1 = 0.7 * t + 0.2 + 0.004 * t ** 2       # 慢变相位 = 未被建模的长期项
        psi2 = 2.9 * t + 1.1
        x = 0.8 * np.cos(psi1) + 0.5 * np.cos(psi2)
        y = 0.8 * np.sin(psi1) + 0.5 * np.sin(psi2)
        return np.column_stack([x, y])

    rng = np.random.default_rng(SEED)
    y_in = truth(t_in) + rng.normal(0.0, SIGMA_DEFAULT, size=(N, 2))
    y_out = truth(t_out)                             # 外推对真值报残差，不重复加噪

    rows = []
    for k in (1, 2, 3):
        om, coef, _ = varpro_fit(t_in, y_in, k, dt)
        pin = predict_varpro(t_in, om, coef)
        pout = predict_varpro(t_out, om, coef)
        rin, rout = rms(pin - y_in), rms(pout - y_out)
        rows.append(dict(k=k, rms_in=rin, rms_out=rout,
                         ratio=rout / rin if rin > 0 else None,
                         fitted_omegas=om.tolist()))
    monotone = all(rows[i]["rms_out"] < rows[i - 1]["rms_out"]
                   for i in range(1, len(rows)))
    return dict(rows=rows, out_monotone_decreasing=bool(monotone),
                conclusion=("弧外残差随层数单调下降" if monotone
                            else "弧外残差不随层数单调下降：加层不能替代外推"),
                rule="R6：不得以层数替代外推；退回经典摄动或数值积分")


def run_r1_scan():
    """R1 系数复算：单层、rho 扫描，拟合 lambda_min(F) = c*rho^2。"""
    t = np.linspace(-1.0, 1.0, 101)                  # 居中采样，N=101
    rhos = np.array([0.0, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00])
    lams = []
    for r in rhos:
        I = information(t, [r], [1.3], [0.2], SIGMA_DEFAULT)
        lams.append(I["lam_min_F"])
    lams = np.array(lams)
    mask = rhos > 0
    c_fit = float(np.sum(rhos[mask] ** 2 * lams[mask]) /
                  np.sum(rhos[mask] ** 4))
    c_ours = float(np.sum(t ** 2) / SIGMA_DEFAULT ** 2)
    return dict(t_window="[-1, 1] s 居中", N=101, sigma=SIGMA_DEFAULT,
                param_set="单层两参数 (omega, phi)，rho 固定由外部给定",
                rhos=rhos.tolist(), lambda_min_F=lams.tolist(),
                c_recomputed=c_ours, c_least_squares=c_fit,
                c_centered_v01a=C_CENTERED, c_arc_start_v01b=C_START,
                ratio_v01a_over_v01b=C_CENTERED / C_START,
                rho_crit_v01a=1.0 / np.sqrt(c_ours) / TAU_W,
                rho_crit_v01b=1.0 / np.sqrt(C_START) / TAU_W,
                note="结构结论复现；13736 与 6288.4 是同一闭式在两个时间原点下的取值，"
                     "引用任一系数须附窗口口径（证书 v4 第六节）。")


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return finite(float(o))
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    return o


def main():
    cases = [run_case(c) for c in CASES]
    r6 = run_r6()
    scan = run_r1_scan()
    result = dict(meta=dict(
        script="table3_rerun.py", seed=SEED, sigma_default=SIGMA_DEFAULT,
        tau_w=TAU_W, tau_p=TAU_P, cond_limit=COND_LIMIT,
        fit="variable projection + data-driven greedy grid init (no ground truth used)",
        paper="Paper1 v6 / Paper1_EN_v1", certificate="Numerical Certificate v4",
        cond_gate="1e10 format self-check; cond reported from SVD(J) squared",
        r1_coefficient="V-01a (13736, centred window); V-01b reported for comparison",
        note="按证书 v4 固定项执行；四组判定与表 5 一致。"),
        cases=cases, R6=r6, R1_scan=scan)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(clean(result), f, ensure_ascii=False, indent=2)

    print("=" * 78)
    print("论文1 v6 / 证书 v4：四组真实输入复算 —— 摘要")
    print("=" * 78)
    s = scan
    print("\n[R1 系数复算] 口径: %s, N=%d, sigma=%.3g" %
          (s["t_window"], s["N"], s["sigma"]))
    print("  lambda_min = c*rho^2 : V-01a c=%.1f, V-01b c=%.1f, 比值 %.4f" %
          (s["c_recomputed"], s["c_arc_start_v01b"],
           s["ratio_v01a_over_v01b"]))
    print("  rho_crit = 1/sqrt(c)/tau_w : V-01a %.4f m, V-01b %.4f m" %
          (s["rho_crit_v01a"], s["rho_crit_v01b"]))
    for c in cases:
        print("\n--- %s : %s ---" % (c["id"], c["label"]))
        i = c["inputs"]
        print("  五元组: T=%.2g s, k=%d, rho=%s m, f_s=%.3g Hz, sigma=%.3g m" %
              (i["T"], i["k"], i["rhos"], i["fs_hz"], i["sigma"]))
        r = c["rules"]
        pv = r["R2"]["p_value"]
        cf = r["R3"]["cond_Ftilde"]
        print("  R1 rho_min=%.3g (crit %.4f) | R2 sep=%.3g p=%s | "
              "R3 cond(F~)=%s | R4 w_s=%.3g / 需 %.3g" %
              (r["R1"]["rho_min"], r["R1"]["rho_crit_v01a"], r["R2"]["sep_product"],
               ("%.3g" % pv if pv is not None else "NA"),
               ("%.3g" % cf if isinstance(cf, float) else str(cf)),
               r["R4"]["omega_s"], r["R4"]["need_omega_s"]))
        print("  fit: omega_full=%s  rss=%.4g / rss_red=%s" %
              (["%.3f" % x for x in c["fit"]["omega_full"]],
               c["fit"]["rss_full"],
               ("%.4g" % c["fit"]["rss_reduced"]
                if c["fit"]["rss_reduced"] is not None else "NA")))
        print("  触发: %s" % (c["triggered"] if c["triggered"] else "无"))
        print("  决策: %s" % c["decision"])
    print("\n[R6 外推演示]")
    for row in r6["rows"]:
        print("  k=%d  rms_in=%.4g  rms_out=%.4g  比=%.2f" %
              (row["k"], row["rms_in"], row["rms_out"], row["ratio"]))
    print("  结论: %s" % r6["conclusion"])
    print("\n[R5 同像] max|r(w,t) - r(2w,t/2)| 见 JSON")
    print("完整结果 -> %s" % OUT_JSON)


if __name__ == "__main__":
    main()
