# -*- coding: utf-8 -*-
"""统计分布函数。

优先使用 scipy；若运行环境（部分 QGIS 发行版）未安装 scipy，
则退回到纯 Python 实现的正则化不完全 Beta 函数，保证插件零额外依赖可用。

参考文献
--------
Wang J.F. et al. (2010), IJGIS 24(1):107-127
王劲峰, 徐成东 (2017) 地理学报 72(1):116-134
"""
from __future__ import annotations

import math

try:  # scipy 是可选加速项，不是必需依赖
    from scipy import stats as _scipy_stats
except Exception:  # pragma: no cover
    _scipy_stats = None

__all__ = [
    "has_scipy",
    "f_sf",
    "f_cdf",
    "t_sf",
    "t_two_sided_p",
    "f_two_sided_p",
]


def has_scipy() -> bool:
    """当前环境是否可用 scipy（仅影响计算速度，不影响结果）。"""
    return _scipy_stats is not None


# --------------------------------------------------------------------------
# 正则化不完全 Beta 函数 I_x(a, b)，Numerical Recipes 连分式实现
# --------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 300
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """正则化不完全 Beta 函数 I_x(a,b)。"""
    if a <= 0 or b <= 0:
        return float("nan")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


# --------------------------------------------------------------------------
# F 分布
# --------------------------------------------------------------------------

def f_cdf(f_value: float, df1: float, df2: float) -> float:
    """P(F <= f)。"""
    if _scipy_stats is not None:
        return float(_scipy_stats.f.cdf(f_value, df1, df2))
    if df1 <= 0 or df2 <= 0:
        return float("nan")
    if f_value <= 0:
        return 0.0
    x = df1 * f_value / (df1 * f_value + df2)
    return _betai(df1 / 2.0, df2 / 2.0, x)


def f_sf(f_value: float, df1: float, df2: float) -> float:
    """P(F > f)，右尾概率（因子探测、生态探测使用）。"""
    if _scipy_stats is not None:
        return float(_scipy_stats.f.sf(f_value, df1, df2))
    if df1 <= 0 or df2 <= 0:
        return float("nan")
    if f_value <= 0:
        return 1.0
    if not math.isfinite(f_value):
        return 0.0
    x = df2 / (df2 + df1 * f_value)
    return _betai(df2 / 2.0, df1 / 2.0, x)


def f_two_sided_p(f_value: float, df1: float, df2: float) -> float:
    """H0: 两方差相等 的双侧 p 值（生态探测）。"""
    if not math.isfinite(f_value) or f_value <= 0:
        return 0.0
    lo = f_cdf(f_value, df1, df2)
    hi = f_sf(f_value, df1, df2)
    return float(min(1.0, max(0.0, 2.0 * min(lo, hi))))


# --------------------------------------------------------------------------
# t 分布
# --------------------------------------------------------------------------

def t_sf(t_value: float, df: float) -> float:
    """P(T > t)，右尾概率。"""
    if _scipy_stats is not None:
        return float(_scipy_stats.t.sf(t_value, df))
    if df <= 0:
        return float("nan")
    x = df / (df + t_value * t_value)
    p = 0.5 * _betai(df / 2.0, 0.5, x)
    return p if t_value > 0 else 1.0 - p


def t_two_sided_p(t_value: float, df: float) -> float:
    """H0: 两均值相等 的双侧 p 值（风险探测 Welch t 检验）。"""
    if not math.isfinite(t_value) or df <= 0:
        return 0.0
    return float(min(1.0, max(0.0, 2.0 * t_sf(abs(t_value), df))))
