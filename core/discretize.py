# -*- coding: utf-8 -*-
"""连续变量自动离散化（前处理核心）。

支持方法
--------
auto               自动：已是低基数类别量则直接作为分层，否则用自然断点
natural_breaks     Fisher-Jenks 自然断点（带 GVF 拟合优度）
quantile           分位数
equal_interval     等间距
geometric_interval 几何间隔（适用于长尾/正值数据）
standard_deviation 标准差（以均值为中心）
kmeans             一维 K-Means 聚类
manual             自定义断点（逗号/空格分隔）
categorical        类别量，直接编码

设计要点：
* 全程只依赖 numpy；
* 对缺失值返回标签 -1，交由探测器按因子剔除；
* 空类自动压缩并重编码，保证层号 0..L-1 连续；
* Jenks 对大样本做保形抽稀，避免 O(n^2 k) 爆炸。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

METHOD_LABELS: Dict[str, str] = {
    "auto": "自动（推荐）",
    "natural_breaks": "自然断点 Jenks",
    "quantile": "分位数 Quantile",
    "equal_interval": "等间距",
    "geometric_interval": "几何间隔",
    "standard_deviation": "标准差",
    "kmeans": "一维 K-Means",
    "manual": "自定义断点",
    "categorical": "类别量（不离散）",
}

METHOD_KEYS: List[str] = [
    "auto", "natural_breaks", "quantile", "equal_interval",
    "geometric_interval", "standard_deviation", "kmeans", "manual",
]

_EPS = 1e-12


@dataclass
class DiscretizationResult:
    """单个因子的离散化结果。"""
    name: str
    method: str
    requested_method: str
    labels: np.ndarray                 # -1 表示缺失
    breaks: List[float] = field(default_factory=list)
    intervals: List[str] = field(default_factory=list)
    counts: List[int] = field(default_factory=list)
    n_classes: int = 0
    gvf: float = 0.0                   # goodness of variance fit
    kind: str = "interval"             # interval | categorical | constant
    n_valid: int = 0
    n_missing: int = 0
    notes: List[str] = field(default_factory=list)

    @property
    def method_label(self) -> str:
        return METHOD_LABELS.get(self.method, self.method)

    def to_dict(self) -> dict:
        return {
            "因子": self.name,
            "方法": self.method_label,
            "实际分层数": self.n_classes,
            "有效样本": self.n_valid,
            "缺失样本": self.n_missing,
            "拟合优度GVF": round(self.gvf, 6),
            "断点": " | ".join(f"{b:.6g}" for b in self.breaks),
            "备注": "；".join(self.notes),
        }


def _as_float_array(values) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in "OUS":
        out = np.full(arr.shape, np.nan, dtype=float)
        flat_in = arr.ravel()
        flat_out = out.ravel()
        for i, v in enumerate(flat_in):
            try:
                flat_out[i] = float(v)
            except (TypeError, ValueError):
                flat_out[i] = np.nan
        return out.ravel().astype(float)
    return np.asarray(arr, dtype=float).ravel()


def _integer_like(uniq: np.ndarray) -> bool:
    return bool(np.all(np.abs(uniq - np.round(uniq)) < 1e-9))


def _interval_labels(breaks: Sequence[float], vmin: float, vmax: float) -> List[str]:
    """由内部断点生成可读区间文本。"""
    edges = [vmin] + [float(b) for b in breaks] + [vmax]
    out = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        left = "(" if i > 0 else "["
        out.append(f"{left}{lo:.4g}, {hi:.4g}]")
    return out


def _compact(raw_labels: np.ndarray, n_classes: int):
    """去掉空类并把层号重编码为 0..L-1。"""
    counts_all = np.bincount(raw_labels, minlength=n_classes)
    kept = np.flatnonzero(counts_all > 0)
    mapping = np.full(n_classes, -1, dtype=int)
    mapping[kept] = np.arange(kept.size)
    compact = mapping[raw_labels]
    return compact, kept, counts_all[kept]


# --------------------------------------------------------------------------
# 各类断点算法
# --------------------------------------------------------------------------

def _fisher_jenks_breaks(v_sorted: np.ndarray, k: int, max_sample: int = 3000) -> np.ndarray:
    """Fisher-Jenks 自然断点，返回内部断点（升序）。

    动态规划：dp[l, j] = 前 j 个值分成 l 类的最小层内平方和。
    内层对 i 做 numpy 向量化，n=3000、k<=10 时约 1~2 秒。
    """
    if v_sorted.size > max_sample:
        idx = np.unique(np.linspace(0, v_sorted.size - 1, max_sample).astype(int))
        v = v_sorted[idx]
    else:
        v = v_sorted
    n = v.size
    k = max(1, min(int(k), n))
    if k <= 1 or n <= 1:
        return np.array([], dtype=float)

    cum1 = np.concatenate(([0.0], np.cumsum(v)))
    cum2 = np.concatenate(([0.0], np.cumsum(v * v)))
    dp = np.full((k + 1, n + 1), np.inf)
    split = np.zeros((k + 1, n + 1), dtype=int)

    j1 = np.arange(1, n + 1, dtype=float)
    dp[1, 1:] = cum2[1:] - cum1[1:] ** 2 / j1

    for level in range(2, k + 1):
        for j in range(level, n + 1):
            i = np.arange(level - 1, j)
            seg_sum = cum1[j] - cum1[i]
            seg_sq = cum2[j] - cum2[i]
            cnt = (j - i).astype(float)
            cost = seg_sq - seg_sum * seg_sum / cnt
            total = dp[level - 1, i] + cost
            best = int(np.argmin(total))
            dp[level, j] = total[best]
            split[level, j] = i[best]

    breaks: List[float] = []
    j = n
    for level in range(k, 1, -1):
        i = int(split[level, j])
        if 0 < i < n:
            b = (v[i - 1] + v[i]) / 2.0
            if v[0] < b < v[-1]:
                breaks.append(float(b))
        j = i
    return np.array(sorted(set(breaks)), dtype=float)


def _quantile_breaks(v: np.ndarray, k: int) -> np.ndarray:
    probs = np.linspace(0.0, 1.0, k + 1)[1:-1]
    b = np.unique(np.quantile(v, probs))
    return b[(b > v.min()) & (b < v.max())]


def _equal_breaks(v: np.ndarray, k: int) -> np.ndarray:
    b = np.linspace(v.min(), v.max(), k + 1)[1:-1]
    return np.unique(b)


def _geometric_breaks(v: np.ndarray, k: int) -> np.ndarray:
    lo, hi = float(v.min()), float(v.max())
    offset = 0.0
    if lo <= 0:
        offset = abs(lo) + (hi - lo) * 0.01 + 1.0
    shifted_lo, shifted_hi = lo + offset, hi + offset
    b = np.geomspace(shifted_lo, shifted_hi, k + 1)[1:-1] - offset
    return np.unique(b[(b > lo) & (b < hi)])


def _stddev_breaks(v: np.ndarray, k: int) -> np.ndarray:
    mu = float(v.mean())
    sd = float(v.std(ddof=1))
    if sd <= _EPS:
        return np.array([], dtype=float)
    offsets = (np.arange(1, k) - k / 2.0) * sd
    b = np.unique(mu + offsets)
    return b[(b > v.min()) & (b < v.max())]


def _kmeans_breaks(v: np.ndarray, k: int, max_iter: int = 200) -> np.ndarray:
    k = max(1, min(int(k), np.unique(v).size))
    if k <= 1:
        return np.array([], dtype=float)
    centers = np.quantile(v, (np.arange(k) + 0.5) / k)
    for _ in range(max_iter):
        assign = np.argmin(np.abs(v[:, None] - centers[None, :]), axis=1)
        new = centers.copy()
        for c in range(k):
            mask = assign == c
            if mask.any():
                new[c] = v[mask].mean()
        new = np.sort(new)
        if np.allclose(new, centers, atol=_EPS):
            break
        centers = new
    b = (centers[:-1] + centers[1:]) / 2.0
    return np.unique(b[(b > v.min()) & (b < v.max())])


def _parse_manual_breaks(text) -> List[float]:
    if text is None:
        return []
    if isinstance(text, (list, tuple, np.ndarray)):
        items = list(text)
    else:
        items = str(text).replace("，", ",").replace(";", ",").split(",")
    out = []
    for it in items:
        s = str(it).strip()
        if not s:
            continue
        try:
            out.append(float(s))
        except ValueError:
            raise ValueError(f"自定义断点中含无法解析的数值：{s!r}")
    return sorted(set(out))


# --------------------------------------------------------------------------
# 主入口
# --------------------------------------------------------------------------

def discretize(values, name: str = "X", method: str = "auto", n_classes: int = 5,
               manual_breaks=None, max_jenks_sample: int = 3000) -> DiscretizationResult:
    """把一个连续（或类别）变量离散化为分层标签。

    Parameters
    ----------
    values : array-like
        原始变量，允许 NaN / None / 字符串数值。
    method : str
        METHOD_KEYS 之一。
    n_classes : int
        目标分类数（2~20）。
    manual_breaks : str | sequence | None
        method='manual' 时的自定义断点。
    """
    requested = method if method in METHOD_LABELS else "auto"
    k = int(max(2, min(20, n_classes)))
    x = _as_float_array(values)
    finite = np.isfinite(x)
    n_valid = int(finite.sum())
    n_missing = int(x.size - n_valid)
    labels = np.full(x.shape, -1, dtype=np.int32)
    notes: List[str] = []

    if n_valid == 0:
        return DiscretizationResult(
            name=name, method="categorical", requested_method=requested,
            labels=labels, n_valid=0, n_missing=n_missing, kind="constant",
            notes=["全部为缺失值，无法离散化"],
        )

    v_all = x[finite]
    vmin, vmax = float(v_all.min()), float(v_all.max())
    uniq = np.unique(v_all)
    v_sorted = np.sort(v_all)

    # 常量变量：单分层
    if uniq.size <= 1 or (vmax - vmin) <= _EPS:
        labels[finite] = 0
        return DiscretizationResult(
            name=name, method="categorical", requested_method=requested,
            labels=labels, intervals=[f"= {vmin:.6g}"], counts=[n_valid],
            n_classes=1, n_valid=n_valid, n_missing=n_missing, kind="constant",
            gvf=0.0, notes=["该变量为常量，仅形成 1 个分层，探测时将被跳过"],
        )

    eff_method = requested
    if eff_method == "auto":
        if uniq.size <= max(k, 12) and _integer_like(uniq):
            eff_method = "categorical"
            notes.append("识别为低基数类别量，直接作为分层")
        else:
            eff_method = "natural_breaks"
            notes.append("自动选择自然断点法")

    kind = "interval"
    if eff_method == "categorical":
        raw = np.searchsorted(uniq, v_all, side="left").astype(int)
        breaks = [float(b) for b in uniq[:-1]]
        intervals = [f"= {u:.6g}" for u in uniq]
        kind = "categorical"
        n_raw_classes = uniq.size
    else:
        if eff_method == "natural_breaks":
            breaks_raw = _fisher_jenks_breaks(v_sorted, k, max_jenks_sample)
            if v_sorted.size > max_jenks_sample:
                notes.append(f"Jenks 计算抽稀至 {max_jenks_sample} 个代表值以控制耗时")
        elif eff_method == "quantile":
            breaks_raw = _quantile_breaks(v_all, k)
        elif eff_method == "equal_interval":
            breaks_raw = _equal_breaks(v_all, k)
        elif eff_method == "geometric_interval":
            breaks_raw = _geometric_breaks(v_all, k)
            if vmin <= 0:
                notes.append("存在非正值，几何间隔已做正偏移处理")
        elif eff_method == "standard_deviation":
            breaks_raw = _stddev_breaks(v_all, k)
        elif eff_method == "kmeans":
            breaks_raw = _kmeans_breaks(v_all, k)
        elif eff_method == "manual":
            breaks_raw = np.array(_parse_manual_breaks(manual_breaks), dtype=float)
            breaks_raw = breaks_raw[(breaks_raw > vmin) & (breaks_raw < vmax)]
            if breaks_raw.size == 0:
                notes.append("未解析到有效自定义断点，已回退为分位数法")
                eff_method = "quantile"
                breaks_raw = _quantile_breaks(v_all, k)
        else:
            eff_method = "quantile"
            breaks_raw = _quantile_breaks(v_all, k)
            notes.append("未知方法，已回退为分位数法")

        breaks = [float(b) for b in np.asarray(breaks_raw, dtype=float)]
        raw = np.searchsorted(np.asarray(breaks, dtype=float), v_all, side="right").astype(int) \
            if breaks else np.zeros(n_valid, dtype=int)
        n_raw_classes = len(breaks) + 1
        intervals = _interval_labels(breaks, vmin, vmax)

    compact, kept, counts = _compact(raw, n_raw_classes)
    labels[finite] = compact
    used_intervals = [intervals[int(i)] for i in kept] if intervals else []
    used_breaks = list(breaks)  # 断点全集，供报告与复现使用

    # GVF = (SST - SSW) / SST，越大说明分层内越同质
    gvf = 0.0
    sst = float(((v_all - v_all.mean()) ** 2).sum())
    if sst > _EPS:
        ssw = 0.0
        for c in range(compact.max() + 1):
            seg = v_all[compact == c]
            if seg.size:
                ssw += float(((seg - seg.mean()) ** 2).sum())
        gvf = float(np.clip((sst - ssw) / sst, 0.0, 1.0))

    if len(used_breaks) < k - 1:
        notes.append(f"因数据分布存在并列值，实际分为 {len(kept)} 类（目标 {k} 类）")

    return DiscretizationResult(
        name=name, method=eff_method, requested_method=requested,
        labels=labels, breaks=used_breaks, intervals=used_intervals,
        counts=[int(c) for c in counts], n_classes=int(compact.max() + 1),
        gvf=gvf, kind=kind, n_valid=n_valid, n_missing=n_missing, notes=notes,
    )


def batch_discretize(columns: Dict[str, object], plans: Dict[str, dict],
                     progress=None) -> Dict[str, DiscretizationResult]:
    """按 per-factor 方案批量离散化。plans[name] = {'method','n_classes','manual_breaks'}。"""
    out: Dict[str, DiscretizationResult] = {}
    total = max(1, len(columns))
    for i, (name, values) in enumerate(columns.items()):
        p = plans.get(name, {}) or {}
        out[name] = discretize(
            values, name=name,
            method=p.get("method", "auto"),
            n_classes=p.get("n_classes", 5),
            manual_breaks=p.get("manual_breaks"),
        )
        if progress:
            progress(i + 1, total, f"离散化：{name} → {out[name].n_classes} 类")
    return out
