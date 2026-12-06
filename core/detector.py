# -*- coding: utf-8 -*-
"""地理探测器四大探测器与全流程编排（纯 numpy，无 PyQGIS 依赖）。

公式依据
--------
1) 分异及因子探测
   q = 1 - SSW/SST,  SSW = Σ_h N_h σ_h²,  SST = N σ²
   F = (N-L)/(L-1) · q/(1-q) ~ F(L-1, N-L)  (H0 下 λ=0)
2) 风险探测：两分层均值差异的 Welch t 检验
   t = (Ȳ_a - Ȳ_b) / sqrt(Var_a/N_a + Var_b/N_b)
   df = (Var_a/N_a + Var_b/N_b)² /
        [ (Var_a/N_a)²/(N_a-1) + (Var_b/N_b)²/(N_b-1) ]
3) 生态探测：两因子层内方差之和的差异（F 检验）
   F = N₁(N₂-1)·SSW₁ / [ N₂(N₁-1)·SSW₂ ],  df=(N₁-1, N₂-1)
4) 交互探测：X1∩X2 叠加分层后的 q 值，与 q(X1)、q(X2) 比较判型

参考：Wang J.F. et al. (2010) IJGIS 24(1):107-127；
      王劲峰, 徐成东 (2017) 地理学报 72(1):116-134。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Sequence

import numpy as np

from .discretize import DiscretizationResult, batch_discretize
from .stats import f_sf, f_cdf, f_two_sided_p, t_two_sided_p

_EPS = 1e-12

INTERACTION_TYPES = [
    "非线性减弱", "单因子非线性减弱", "双因子增强", "独立", "非线性增强",
]

DIAGONAL_TYPE = "单因子（自身）"

INTERACTION_DESCRIPTIONS = {
    "非线性减弱": "q(X1∩X2) < Min(q(X1),q(X2))：双因子共同作用反而削弱解释力",
    "单因子非线性减弱": "Min(q1,q2) < q(X1∩X2) < Max(q1,q2)：交互作用弱于较强单因子",
    "双因子增强": "q(X1∩X2) > Max(q1,q2)：双因子共同作用增强解释力",
    "独立": "q(X1∩X2) = q(X1)+q(X2)：两因子相互独立",
    "非线性增强": "q(X1∩X2) > q(X1)+q(X2)：非线性协同增强",
    DIAGONAL_TYPE: "对角线：因子与自身叠加，q(X∩X) = q(X)，仅作参照",
}


# --------------------------------------------------------------------------
# 结果数据结构
# --------------------------------------------------------------------------

@dataclass
class StrataStat:
    n: int
    n_strata: int
    ssw: float
    sst: float
    q: float
    strata_ids: np.ndarray
    counts: np.ndarray
    means: np.ndarray
    variances: np.ndarray  # 样本方差 ddof=1
    stds: np.ndarray


@dataclass
class FactorStat:
    name: str
    q: float
    f_value: float
    p_value: float
    df1: int
    df2: int
    n: int
    n_strata: int
    ssw: float
    sst: float
    significant: bool
    rank: int = 0


@dataclass
class RiskFactorStat:
    name: str
    strata_ids: List[int]
    intervals: List[str]
    counts: List[int]
    means: List[float]
    stds: List[float]
    variances: List[float]
    t_matrix: np.ndarray
    p_matrix: np.ndarray
    sig_matrix: np.ndarray  # bool
    alpha: float


@dataclass
class EcologicalStat:
    names: List[str]
    f_matrix: np.ndarray
    p_matrix: np.ndarray
    sig_matrix: np.ndarray  # bool
    df1_matrix: np.ndarray
    df2_matrix: np.ndarray
    alpha: float


@dataclass
class InteractionStat:
    names: List[str]
    q_matrix: np.ndarray
    type_matrix: List[List[str]]
    q_single: Dict[str, float]
    details: List[dict]
    alpha: float


@dataclass
class DiscretizationPlan:
    method: str = "auto"
    n_classes: int = 5
    manual_breaks: Optional[str] = None

    def as_dict(self) -> dict:
        return {"method": self.method, "n_classes": self.n_classes,
                "manual_breaks": self.manual_breaks}


@dataclass
class GeoDetectorResult:
    """一次完整工作流的全部结果。"""
    y_name: str
    n: int
    alpha: float
    generated_at: str
    source: str
    params: dict
    factors: List[FactorStat] = field(default_factory=list)
    discretizations: Dict[str, DiscretizationResult] = field(default_factory=dict)
    risk: Dict[str, RiskFactorStat] = field(default_factory=dict)
    ecological: Optional[EcologicalStat] = None
    interaction: Optional[InteractionStat] = None
    y_summary: dict = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def factor_names(self) -> List[str]:
        return [f.name for f in self.factors]

    def q_dict(self) -> Dict[str, float]:
        return {f.name: f.q for f in self.factors}

    def summary_rows(self) -> List[dict]:
        rows = []
        for f in self.factors:
            rows.append({
                "因子": f.name, "q值": f.q, "p值": f.p_value,
                "F值": f.f_value, "显著性(p<%g)" % self.alpha: "是" if f.significant else "否",
                "分层数": f.n_strata, "有效样本": f.n,
            })
        return rows


# --------------------------------------------------------------------------
# 基础统计
# --------------------------------------------------------------------------

def strata_statistics(y: np.ndarray, labels: np.ndarray) -> Optional[StrataStat]:
    """计算某一分层方案下的 SSW/SST/q 及各层统计量。缺失标签 -1 自动剔除。"""
    y = np.asarray(y, dtype=float).ravel()
    lab = np.asarray(labels).ravel()
    if y.size != lab.size:
        raise ValueError("Y 与分层标签长度不一致")
    mask = np.isfinite(y) & (lab >= 0)
    yv = y[mask]
    lv = lab[mask].astype(int)
    n = int(yv.size)
    if n == 0:
        return None

    grand = float(yv.mean())
    sst = float(((yv - grand) ** 2).sum())
    uniq, inv = np.unique(lv, return_inverse=True)
    counts = np.bincount(inv, minlength=uniq.size).astype(int)

    means = np.zeros(uniq.size)
    variances = np.zeros(uniq.size)
    ssw = 0.0
    for h in range(uniq.size):
        seg = yv[inv == h]
        mh = float(seg.mean())
        means[h] = mh
        variances[h] = float(seg.var(ddof=1)) if seg.size > 1 else 0.0
        ssw += float(((seg - mh) ** 2).sum())
    q = float(np.clip(1.0 - ssw / sst, 0.0, 1.0)) if sst > _EPS else 0.0

    return StrataStat(
        n=n, n_strata=int(uniq.size), ssw=ssw, sst=sst, q=q,
        strata_ids=uniq.astype(int), counts=counts, means=means,
        variances=variances, stds=np.sqrt(variances),
    )


def factor_detector(y: np.ndarray, labels: np.ndarray, name: str,
                    alpha: float = 0.05) -> Optional[FactorStat]:
    """分异及因子探测：q 值与非中心 F 检验（H0 下 λ=0）。"""
    st = strata_statistics(y, labels)
    if st is None or st.n_strata < 2 or st.n <= st.n_strata:
        return None
    q = st.q
    df1 = st.n_strata - 1
    df2 = st.n - st.n_strata
    if q >= 1.0 - _EPS:
        f_value, p_value = float("inf"), 0.0
    elif q <= _EPS:
        f_value, p_value = 0.0, 1.0
    else:
        f_value = (st.n - st.n_strata) / (st.n_strata - 1.0) * q / (1.0 - q)
        p_value = float(f_sf(f_value, df1, df2))
    return FactorStat(
        name=name, q=q, f_value=f_value, p_value=p_value,
        df1=int(df1), df2=int(df2), n=st.n, n_strata=st.n_strata,
        ssw=st.ssw, sst=st.sst, significant=bool(p_value < alpha),
    )


def risk_detector(y: np.ndarray, labels: np.ndarray, name: str,
                  intervals: Sequence[str], alpha: float = 0.05) -> Optional[RiskFactorStat]:
    """风险探测：各分层 Y 均值 + 两两分层 Welch t 检验。"""
    st = strata_statistics(y, labels)
    if st is None or st.n_strata < 2:
        return None
    L = st.n_strata
    t_mat = np.full((L, L), np.nan)
    p_mat = np.full((L, L), np.nan)
    sig = np.zeros((L, L), dtype=bool)

    for a in range(L):
        for b in range(a + 1, L):
            na, nb = int(st.counts[a]), int(st.counts[b])
            va, vb = float(st.variances[a]), float(st.variances[b])
            ma, mb = float(st.means[a]), float(st.means[b])
            if na < 2 or nb < 2:
                t_val, p_val = float("nan"), float("nan")
            else:
                se2 = va / na + vb / nb
                if se2 <= _EPS:
                    if abs(ma - mb) <= _EPS:
                        t_val, p_val = 0.0, 1.0
                    else:
                        t_val, p_val = float("inf"), 0.0
                else:
                    t_val = (ma - mb) / math.sqrt(se2)
                    num = se2 ** 2
                    den = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
                    df = num / den if den > _EPS else float("nan")
                    p_val = t_two_sided_p(t_val, df) if math.isfinite(df) else float("nan")
            t_mat[a, b] = t_mat[b, a] = t_val
            p_mat[a, b] = p_mat[b, a] = p_val
            if np.isfinite(p_val):
                sig[a, b] = sig[b, a] = bool(p_val < alpha)

    ints = list(intervals)
    while len(ints) < L:
        ints.append(f"分层 {len(ints) + 1}")
    return RiskFactorStat(
        name=name, strata_ids=[int(i) for i in st.strata_ids],
        intervals=ints[:L], counts=[int(c) for c in st.counts],
        means=[float(m) for m in st.means], stds=[float(s) for s in st.stds],
        variances=[float(v) for v in st.variances],
        t_matrix=t_mat, p_matrix=p_mat, sig_matrix=sig, alpha=alpha,
    )


def ecological_detector(y: np.ndarray, label_columns: Dict[str, np.ndarray],
                        alpha: float = 0.05) -> Optional[EcologicalStat]:
    """生态探测：两两因子层内方差之和的 F 检验（双侧）。

    F = N₁(N₂-1)·SSW₁ / [N₂(N₁-1)·SSW₂]，自由度 (N₁-1, N₂-1)。
    F > 1 表示 X1 的层内离散更大、解释力更弱。
    """
    names = list(label_columns.keys())
    m = len(names)
    if m < 2:
        return None
    stats = {nm: strata_statistics(y, label_columns[nm]) for nm in names}
    f_mat = np.full((m, m), np.nan)
    p_mat = np.full((m, m), np.nan)
    sig = np.zeros((m, m), dtype=bool)
    d1 = np.full((m, m), np.nan)
    d2 = np.full((m, m), np.nan)

    for i in range(m):
        for j in range(i + 1, m):
            s1, s2 = stats[names[i]], stats[names[j]]
            if s1 is None or s2 is None or s1.n < 2 or s2.n < 2:
                continue
            df1, df2 = s1.n - 1, s2.n - 1
            denom = s2.n * (s1.n - 1) * s2.ssw
            if denom <= _EPS:
                f_val, p_val = float("inf"), 0.0
            else:
                f_val = s1.n * (s2.n - 1) * s1.ssw / denom
                p_val = f_two_sided_p(f_val, df1, df2) if math.isfinite(f_val) else 0.0
            f_mat[i, j], f_mat[j, i] = f_val, (1.0 / f_val if f_val > 0 else np.nan)
            p_mat[i, j] = p_mat[j, i] = p_val
            d1[i, j], d2[i, j] = df1, df2
            d1[j, i], d2[j, i] = df2, df1
            sig[i, j] = sig[j, i] = bool(p_val < alpha)
    return EcologicalStat(names=names, f_matrix=f_mat, p_matrix=p_mat,
                          sig_matrix=sig, df1_matrix=d1, df2_matrix=d2, alpha=alpha)


def classify_interaction(q1: float, q2: float, q12: float, tol: float = 1e-9) -> str:
    """王劲峰(2017) 五类交互作用判据。"""
    qmin, qmax = min(q1, q2), max(q1, q2)
    qsum = q1 + q2
    if q12 < qmin - tol:
        return "非线性减弱"
    if q12 > qsum + tol:
        return "非线性增强"
    if abs(q12 - qsum) <= tol:
        return "独立"
    if q12 > qmax + tol:
        return "双因子增强"
    return "单因子非线性减弱"


def interaction_detector(y: np.ndarray, label_columns: Dict[str, np.ndarray],
                         alpha: float = 0.05) -> Optional[InteractionStat]:
    """交互探测：叠加分层 X1∩X2，计算 q(X1∩X2) 并判型。"""
    names = list(label_columns.keys())
    m = len(names)
    if m < 2:
        return None
    y = np.asarray(y, dtype=float).ravel()
    q_single = {}
    for nm in names:
        st = strata_statistics(y, label_columns[nm])
        q_single[nm] = st.q if st else float("nan")

    q_mat = np.full((m, m), np.nan)
    type_mat = [["" for _ in range(m)] for _ in range(m)]
    details: List[dict] = []

    for i in range(m):
        for j in range(i, m):
            a, b = names[i], names[j]
            la = np.asarray(label_columns[a]).ravel()
            lb = np.asarray(label_columns[b]).ravel()
            mask = np.isfinite(y) & (la >= 0) & (lb >= 0)
            pairs = np.column_stack((la[mask].astype(np.int64), lb[mask].astype(np.int64)))
            if pairs.size == 0:
                combined = np.array([], dtype=int)
            else:
                _, combined = np.unique(pairs, axis=0, return_inverse=True)
            st = strata_statistics(y[mask], combined) if mask.any() else None
            q12 = st.q if st else float("nan")
            q_mat[i, j] = q_mat[j, i] = q12
            if i == j:
                t = DIAGONAL_TYPE
            else:
                t = classify_interaction(q_single[a], q_single[b], q12) if np.isfinite(q12) else "无法判定"
            type_mat[i][j] = type_mat[j][i] = t
            details.append({
                "因子1": a, "因子2": b,
                "q(因子1)": q_single[a], "q(因子2)": q_single[b],
                "q1+q2": q_single[a] + q_single[b], "q(交互)": q12,
                "交互类型": t,
                "判读说明": INTERACTION_DESCRIPTIONS.get(t, ""),
            })
    return InteractionStat(names=names, q_matrix=q_mat, type_matrix=type_mat,
                           q_single=q_single, details=details, alpha=alpha)


# --------------------------------------------------------------------------
# 一站式工作流
# --------------------------------------------------------------------------

class Cancelled(Exception):
    """用户取消后台计算。"""


def run_workflow(y, x_columns: Dict[str, object], plans: Optional[Dict[str, DiscretizationPlan]] = None,
                 y_name: str = "Y", alpha: float = 0.05, source: str = "",
                 do_risk: bool = True, do_ecological: bool = True,
                 do_interaction: bool = True, progress=None) -> GeoDetectorResult:
    """从原始数据到四大探测结果的完整流程。

    Parameters
    ----------
    y : array-like
        因变量（连续）。
    x_columns : dict[str, array-like]
        自变量原始连续值，键为变量名。
    plans : dict[str, DiscretizationPlan]
        每个因子的离散化方案；缺省用 auto/5 类。
    progress : callable(pct:int, msg:str) | None
        进度回调；可抛出 Cancelled 中断。
    """
    def tick(pct: int, msg: str):
        if progress:
            progress(pct, msg)

    tick(2, "整理输入数据")
    y_arr = np.asarray(y, dtype=float).ravel()
    valid_y = np.isfinite(y_arr)
    n_dropped = int((~valid_y).sum())
    y_arr = y_arr[valid_y]
    cols: Dict[str, np.ndarray] = {}
    for nm, v in x_columns.items():
        arr = np.asarray(v, dtype=float).ravel()
        if arr.size != valid_y.size:
            raise ValueError(f"因子 {nm} 与因变量样本数不一致（{arr.size} vs {valid_y.size}）")
        cols[nm] = arr[valid_y]

    n = int(y_arr.size)
    if n < 4:
        raise ValueError("有效样本数太少（<4），无法进行地理探测")
    if not cols:
        raise ValueError("未选择任何自变量 X")

    warnings: List[str] = []
    if n_dropped:
        warnings.append(f"因变量含 {n_dropped} 个缺失值，已整行剔除")

    plans = plans or {}
    plan_dict = {nm: (plans.get(nm) or DiscretizationPlan()).as_dict() for nm in cols}

    def sub_progress(done: int, total: int, msg: str):
        tick(5 + int(30 * done / max(1, total)), msg)

    tick(5, "自动离散化连续变量")
    disc = batch_discretize(cols, plan_dict, progress=sub_progress)

    label_columns: Dict[str, np.ndarray] = {}
    for nm, d in disc.items():
        if d.n_classes < 2:
            warnings.append(f"因子「{nm}」离散化后仅 {d.n_classes} 个分层，已跳过")
            continue
        if d.n_valid < 4:
            warnings.append(f"因子「{nm}」有效样本不足，已跳过")
            continue
        label_columns[nm] = d.labels
        for note in d.notes:
            if "已回退" in note or "抽稀" in note:
                warnings.append(f"[{nm}] {note}")

    if not label_columns:
        raise ValueError("所有自变量离散化后均不可用，请调整分类数或离散化方法")

    tick(38, "因子探测（q 值 + F 检验）")
    factors: List[FactorStat] = []
    for nm, lab in label_columns.items():
        fs = factor_detector(y_arr, lab, nm, alpha)
        if fs:
            factors.append(fs)
    order = sorted(range(len(factors)), key=lambda i: factors[i].q, reverse=True)
    for rank, idx in enumerate(order, start=1):
        factors[idx].rank = rank

    tick(52, "风险探测（分层均值 + Welch t 检验）")
    risk: Dict[str, RiskFactorStat] = {}
    if do_risk:
        for nm, lab in label_columns.items():
            r = risk_detector(y_arr, lab, nm, disc[nm].intervals, alpha)
            if r:
                risk[nm] = r

    tick(66, "生态探测（层内方差差异 F 检验）")
    eco = ecological_detector(y_arr, label_columns, alpha) if do_ecological and len(label_columns) >= 2 else None

    tick(78, "交互探测（叠加分层 + 五类判型）")
    inter = interaction_detector(y_arr, label_columns, alpha) if do_interaction and len(label_columns) >= 2 else None

    tick(95, "汇总结果")
    finite_y = y_arr[np.isfinite(y_arr)]
    y_summary = {
        "有效样本": int(finite_y.size),
        "均值": float(finite_y.mean()),
        "标准差": float(finite_y.std(ddof=1)) if finite_y.size > 1 else 0.0,
        "最小值": float(finite_y.min()),
        "最大值": float(finite_y.max()),
        "P25": float(np.percentile(finite_y, 25)),
        "中位数": float(np.median(finite_y)),
        "P75": float(np.percentile(finite_y, 75)),
    }

    params = {
        "因变量": y_name,
        "自变量个数": len(label_columns),
        "显著性水平 alpha": alpha,
        "有效样本数": n,
        "执行风险探测": bool(do_risk and risk),
        "执行生态探测": bool(eco is not None),
        "执行交互探测": bool(inter is not None),
        "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "数据来源": source,
        "核心公式": "q=1-SSW/SST; F=(N-L)/(L-1)*q/(1-q)",
        "参考文献": "Wang et al. 2010 IJGIS; 王劲峰, 徐成东 2017 地理学报",
    }

    result = GeoDetectorResult(
        y_name=y_name, n=n, alpha=alpha,
        generated_at=params["生成时间"], source=source, params=params,
        factors=factors, discretizations=disc, risk=risk,
        ecological=eco, interaction=inter, y_summary=y_summary, warnings=warnings,
    )
    tick(100, "计算完成")
    return result
