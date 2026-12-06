# -*- coding: utf-8 -*-
"""结果可视化：q 值柱状图、交互热力图、生态/风险显著性热力图、离散化诊断图。

只依赖 matplotlib（QGIS 自带），Agg 后端，可在后台线程安全出图。
自动探测中文字体；若无 CJK 字体则切换为英文标签，避免乱码方块。
"""
from __future__ import annotations

import os
from collections import OrderedDict
from contextlib import suppress
from typing import Dict, List, Optional

import matplotlib

# Some embedded Python interpreters refuse a backend switch. The default
# backend still renders headless figures, so this failure is harmless.
with suppress(ImportError, AttributeError, ValueError):
    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle

from .detector import GeoDetectorResult, INTERACTION_TYPES, DIAGONAL_TYPE

# --------------------------------------------------------------------------
# 字体与文案
# --------------------------------------------------------------------------

_CJK_CANDIDATES = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
    "Noto Sans CJK JP", "WenQuanYi Micro Hei", "PingFang SC", "Arial Unicode MS",
    "DengXian", "KaiTi",
]
_available_fonts = {f.name for f in font_manager.fontManager.ttflist}
_cjk = next((f for f in _CJK_CANDIDATES if f in _available_fonts), None)
if _cjk:
    plt.rcParams["font.sans-serif"] = [_cjk, "DejaVu Sans"]
    LANG = "zh"
else:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    LANG = "en"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#4A5568"
plt.rcParams["text.color"] = "#1A202C"
plt.rcParams["axes.labelcolor"] = "#1A202C"
plt.rcParams["xtick.color"] = "#1A202C"
plt.rcParams["ytick.color"] = "#1A202C"

TXT = {
    "zh": {
        "q_title": "因子探测 · q 值排序",
        "q_x": "解释力 q 值", "q_y": "自变量 X",
        "q_sig": "★ 表示 p < α（显著）", "q_note": "q 越大表示该因子对 Y 空间分异的解释力越强",
        "inter_q": "交互探测 · q(X1∩X2) 热力图",
        "inter_type": "交互作用类型判读",
        "eco": "生态探测 · F 检验显著性",
        "risk": "风险探测 · 分层均值差异显著性 (t 检验)",
        "disc": "自动离散化诊断 · 直方图与断点",
        "cover": "地理探测器一站式分析报告",
        "summary": "结果摘要",
        "method": "方法与公式说明",
        "yes": "显著", "no": "不显著", "na": "—",
        "unit_q": "q 值", "count": "样本数", "value": "变量值", "freq": "频数",
        "class": "分层", "interval": "区间", "mean": "Y 均值",
        "generated": "生成时间", "samples": "有效样本", "alpha": "显著性水平",
        "source": "数据来源", "factor": "因子", "p": "p 值", "f": "F 值",
        "sig": "显著性", "rank": "排名", "strata": "分层数", "note": "提示",
        "note_empty": "无", "warning": "运行提示",
        "methods": [
            "1. 分异及因子探测：q = 1 - SSW/SST，F = (N-L)/(L-1) · q/(1-q) ~ F(L-1, N-L)",
            "2. 风险探测：两分层 Y 均值差异的 Welch t 检验（近似 t 分布，Welch-Satterthwaite 自由度）",
            "3. 生态探测：F = N1(N2-1)*SSW1 / [N2(N1-1)*SSW2]，双侧 F 检验，df=(N1-1, N2-1)",
            "4. 交互探测：叠加分层 X1∩X2 计算 q(X1∩X2)，按王劲峰(2017) 五类判据分类",
            "",
            "参考文献：Wang J.F. et al. (2010) IJGIS 24(1):107-127；",
            "          王劲峰, 徐成东 (2017) 地理探测器:原理与展望, 地理学报 72(1):116-134。",
            "",
            "说明：q ∈ [0,1]，p 值越小越显著；连续变量需先离散化，本插件已自动完成。",
        ],
    },
    "en": {
        "q_title": "Factor detector - q values",
        "q_x": "q statistic", "q_y": "Explanatory variable X",
        "q_sig": "* p < alpha (significant)", "q_note": "Larger q means stronger explanatory power",
        "inter_q": "Interaction detector - q(X1 & X2) heatmap",
        "inter_type": "Interaction type",
        "eco": "Ecological detector - F test significance",
        "risk": "Risk detector - stratum mean difference (t test)",
        "disc": "Discretization diagnostics - histogram and breaks",
        "cover": "GeoDetector One-Stop Analysis Report",
        "summary": "Summary",
        "method": "Methods and formulas",
        "yes": "Significant", "no": "Not significant", "na": "-",
        "unit_q": "q", "count": "Count", "value": "Value", "freq": "Frequency",
        "class": "Stratum", "interval": "Interval", "mean": "Mean of Y",
        "generated": "Generated", "samples": "Valid samples", "alpha": "Alpha",
        "source": "Data source", "factor": "Factor", "p": "p-value", "f": "F-value",
        "sig": "Significant", "rank": "Rank", "strata": "Strata", "note": "Note",
        "note_empty": "None", "warning": "Warnings",
        "methods": [
            "1. Factor detector: q = 1 - SSW/SST; F = (N-L)/(L-1)*q/(1-q) ~ F(L-1, N-L)",
            "2. Risk detector: Welch t-test between stratum means (Welch-Satterthwaite df)",
            "3. Ecological detector: F = N1(N2-1)*SSW1/[N2(N1-1)*SSW2], two-sided F test",
            "4. Interaction detector: overlay strata X1&X2, classify into 5 types (Wang 2017)",
            "",
            "Reference: Wang J.F. et al. (2010) IJGIS 24(1):107-127;",
            "           Wang & Xu (2017) Acta Geographica Sinica 72(1):116-134.",
        ],
    },
}
T = TXT[LANG]

TYPE_COLORS = {
    "非线性减弱": "#90A4AE", "单因子非线性减弱": "#81C784",
    "双因子增强": "#4FC3F7", "独立": "#FFD54F", "非线性增强": "#E57373",
    DIAGONAL_TYPE: "#CFD8DC",
}
TYPE_COLORS_EN = {
    "Weaken-nonlinear": "#90A4AE", "Weaken-univariate": "#81C784",
    "Enhance-bivariate": "#4FC3F7", "Independent": "#FFD54F",
    "Enhance-nonlinear": "#E57373", "Self (single factor)": "#CFD8DC",
}
_ALL_TYPES_ZH = INTERACTION_TYPES + [DIAGONAL_TYPE]


def _fmt(v, digits=4):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return T["na"]
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.{digits}f}"
    return str(v)


# --------------------------------------------------------------------------
# 各类图
# --------------------------------------------------------------------------

def figure_q_values(result: GeoDetectorResult):
    """q 值柱状图（按 q 降序，显著性加星标）。"""
    fs = sorted(result.factors, key=lambda f: f.q, reverse=True)
    fig, ax = plt.subplots(figsize=(9.2, max(3.6, 0.62 * len(fs) + 1.8)))
    if not fs:
        ax.text(0.5, 0.5, T["na"], ha="center", va="center")
        return fig
    names = [f.name for f in fs]
    qs = [f.q for f in fs]
    ypos = np.arange(len(fs))
    cmap = plt.get_cmap("YlGnBu")
    colors = [cmap(0.35 + 0.55 * (q / max(qs) if max(qs) > 0 else 0)) for q in qs]
    bars = ax.barh(ypos, qs, color=colors, edgecolor="#2B6CB0", linewidth=0.8, height=0.65)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel(T["q_x"])
    ax.set_ylabel(T["q_y"])
    ax.set_title(T["q_title"], fontsize=14, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    for bar, f in zip(bars, fs):
        star = " ★" if f.significant else ""
        ax.text(min(bar.get_width() + 0.012, 0.99), bar.get_y() + bar.get_height() / 2,
                f"{f.q:.4f}{star}", va="center", fontsize=9.5, color="#1A202C")
    fig.text(0.12, 0.015, f"{T['q_sig']} | {T['q_note']}", fontsize=8.5, color="#4A5568")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    return fig


def figure_interaction(result: GeoDetectorResult):
    """交互探测双联图：q 值热力图 + 类型热力图。"""
    inter = result.interaction
    fig = plt.figure(figsize=(12.8, 5.9))
    if inter is None:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, T["na"], ha="center", va="center")
        ax.axis("off")
        return fig

    names = inter.names
    m = len(names)
    q = np.asarray(inter.q_matrix, dtype=float)
    ax1 = fig.add_subplot(1, 2, 1)
    im1 = ax1.imshow(q, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax1.set_xticks(range(m))
    ax1.set_yticks(range(m))
    ax1.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
    ax1.set_yticklabels(names, fontsize=9)
    ax1.set_title(T["inter_q"], fontsize=12, fontweight="bold", pad=10)
    for i in range(m):
        for j in range(m):
            ax1.text(j, i, _fmt(q[i, j], 3), ha="center", va="center", fontsize=8,
                     color="#1A202C" if q[i, j] < 0.62 else "white")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label=T["unit_q"])

    ax2 = fig.add_subplot(1, 2, 2)
    keys = _ALL_TYPES_ZH if LANG == "zh" else list(TYPE_COLORS_EN.keys())
    cmap = ListedColormap([TYPE_COLORS.get(k, TYPE_COLORS_EN.get(k, "#CCCCCC")) for k in keys])
    norm = BoundaryNorm(np.arange(-0.5, len(keys) + 0.5, 1), cmap.N)
    code = np.full((m, m), np.nan)
    for i in range(m):
        for j in range(m):
            t = inter.type_matrix[i][j]
            if LANG == "en":
                mapping = dict(zip(_ALL_TYPES_ZH, TYPE_COLORS_EN.keys()))
                t = mapping.get(t, t)
            if t in keys:
                code[i, j] = keys.index(t)
    ax2.imshow(code, cmap=cmap, norm=norm, aspect="auto")
    ax2.set_xticks(range(m))
    ax2.set_yticks(range(m))
    ax2.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
    ax2.set_yticklabels(names, fontsize=9)
    ax2.set_title(T["inter_type"], fontsize=12, fontweight="bold", pad=10)
    for i in range(m):
        for j in range(m):
            t = inter.type_matrix[i][j]
            if LANG == "en":
                t = dict(zip(INTERACTION_TYPES, TYPE_COLORS_EN.keys())).get(t, t)
            ax2.text(j, i, t, ha="center", va="center", fontsize=7.4,
                     color="#1A202C", wrap=True)
    handles = [Rectangle((0, 0), 1, 1, color=TYPE_COLORS.get(k, TYPE_COLORS_EN.get(k))) for k in keys]
    ax2.legend(handles, keys, loc="upper center", bbox_to_anchor=(0.5, -0.20),
               ncol=2 if LANG == "en" else 3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    return fig


def figure_ecological(result: GeoDetectorResult):
    """生态探测 F 检验显著性热力图。"""
    eco = result.ecological
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    if eco is None:
        ax.text(0.5, 0.5, T["na"], ha="center", va="center")
        ax.axis("off")
        return fig
    m = len(eco.names)
    sig = np.asarray(eco.sig_matrix, dtype=float)
    f = np.asarray(eco.f_matrix, dtype=float)
    cmap = ListedColormap(["#E8F5E9", "#EF9A9A"])
    ax.imshow(sig, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(m))
    ax.set_yticks(range(m))
    ax.set_xticklabels(eco.names, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(eco.names, fontsize=9)
    ax.set_title(T["eco"], fontsize=13, fontweight="bold", pad=12)
    for i in range(m):
        for j in range(m):
            if i == j:
                label = T["na"]
            else:
                label = f"{'Y' if eco.sig_matrix[i, j] else 'N'}\nF={_fmt(f[i, j], 2)}"
            ax.text(j, i, label, ha="center", va="center", fontsize=8.5, color="#1A202C")
    fig.text(0.12, 0.02, f"Y = {T['yes']},  N = {T['no']}", fontsize=8.5, color="#4A5568")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def figure_risk(result: GeoDetectorResult) -> List:
    """风险探测：每个因子一张显著性矩阵小图，每页最多 4 个。"""
    figs: List = []
    if not result.risk:
        return figs
    items = list(result.risk.items())
    for start in range(0, len(items), 4):
        chunk = items[start:start + 4]
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
        axes = np.array(axes).ravel()
        for ax in axes:
            ax.axis("off")
        for ax, (name, rf) in zip(axes, chunk):
            L = len(rf.strata_ids)
            sig = np.asarray(rf.sig_matrix, dtype=float)
            ax.imshow(sig, cmap=ListedColormap(["#E8F5E9", "#EF9A9A"]), vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(L))
            ax.set_yticks(range(L))
            ax.set_xticklabels([str(i) for i in rf.strata_ids], fontsize=8)
            ax.set_yticklabels([str(i) for i in rf.strata_ids], fontsize=8)
            ax.set_title(f"{name}  ({T['class']} 0..{L - 1})", fontsize=10, fontweight="bold")
            for i in range(L):
                for j in range(L):
                    ax.text(j, i, "Y" if rf.sig_matrix[i, j] else ("-" if i == j else "N"),
                            ha="center", va="center", fontsize=7.5, color="#1A202C")
            ax.axis("on")
        fig.suptitle(T["risk"], fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        figs.append(fig)
    return figs


def figure_discretization(result: GeoDetectorResult, x_columns: Optional[Dict[str, object]] = None) -> List:
    """离散化诊断：直方图 + 断点竖线。"""
    figs: List = []
    if not x_columns:
        return figs
    items = [(nm, d) for nm, d in result.discretizations.items() if nm in x_columns]
    for start in range(0, len(items), 4):
        chunk = items[start:start + 4]
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2))
        axes = np.array(axes).ravel()
        for ax in axes:
            ax.axis("off")
        for ax, (name, d) in zip(axes, chunk):
            v = np.asarray(x_columns[name], dtype=float).ravel()
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            ax.hist(v, bins=32, color="#90CAF9", edgecolor="#FFFFFF", linewidth=0.5)
            for b in d.breaks:
                ax.axvline(b, color="#E53935", linestyle="--", linewidth=1.2)
            ax.set_title(f"{name} · {d.method_label} · {d.n_classes} {T['class']} · GVF={d.gvf:.3f}",
                         fontsize=9.5, fontweight="bold")
            ax.set_xlabel(T["value"])
            ax.set_ylabel(T["freq"])
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.axis("on")
        fig.suptitle(T["disc"], fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        figs.append(fig)
    return figs


def figure_cover(result: GeoDetectorResult):
    """PDF 封面。"""
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0.72), 1, 0.28, color="#2B6CB0", transform=ax.transAxes))
    ax.text(0.5, 0.855, T["cover"], ha="center", va="center", fontsize=22,
            fontweight="bold", color="white", transform=ax.transAxes)
    ax.text(0.5, 0.775, "GeoDetector · One-Stop Workflow", ha="center", va="center",
            fontsize=12, color="#E3F2FD", transform=ax.transAxes)

    lines = [
        (T["generated"], result.generated_at),
        (T["samples"], str(result.n)),
        (T["alpha"], f"α = {result.alpha}"),
        (T["q_y"], result.y_name),
        ("X", ", ".join(result.factor_names)),
        (T["source"], result.source or T["na"]),
    ]
    y = 0.64
    for k, v in lines:
        ax.text(0.12, y, f"{k}:", fontsize=11, fontweight="bold", color="#2B6CB0", transform=ax.transAxes)
        ax.text(0.34, y, str(v), fontsize=11, color="#1A202C", transform=ax.transAxes)
        y -= 0.045
    y -= 0.02
    ax.text(0.12, y, T["summary"], fontsize=13, fontweight="bold", color="#2B6CB0", transform=ax.transAxes)
    y -= 0.04
    for f in sorted(result.factors, key=lambda z: z.q, reverse=True)[:12]:
        ax.text(0.14, y, f"#{f.rank}  {f.name}", fontsize=10, color="#1A202C", transform=ax.transAxes)
        ax.text(0.62, y, f"q = {f.q:.4f}", fontsize=10, color="#1A202C", transform=ax.transAxes)
        ax.text(0.80, y, f"p = {f.p_value:.4g}", fontsize=10,
                color="#C62828" if f.significant else "#4A5568", transform=ax.transAxes)
        y -= 0.032
    y -= 0.03
    ax.text(0.12, y, T["warning"], fontsize=12, fontweight="bold", color="#2B6CB0", transform=ax.transAxes)
    y -= 0.035
    for w in (result.warnings or [T["note_empty"]])[:8]:
        ax.text(0.14, y, f"· {w}", fontsize=8.8, color="#4A5568", transform=ax.transAxes)
        y -= 0.028
    ax.text(0.5, 0.035, "Wang et al. (2010) · Wang & Xu (2017)  |  QGIS GeoDetector Plugin",
            ha="center", fontsize=8, color="#718096", transform=ax.transAxes)
    return fig


def figure_summary_table(result: GeoDetectorResult):
    """PDF 内的因子探测结果表格页。"""
    fig, ax = plt.subplots(figsize=(8.27, 8.0))
    ax.axis("off")
    ax.set_title(T["summary"], fontsize=15, fontweight="bold", pad=16)
    headers = [T["rank"], T["factor"], "q", T["p"], T["f"], "df1", "df2",
               T["strata"], T["sig"]]
    rows = []
    for f in sorted(result.factors, key=lambda z: z.rank):
        rows.append([str(f.rank), f.name, f"{f.q:.4f}", f"{f.p_value:.4g}",
                     f"{f.f_value:.3f}", str(f.df1), str(f.df2), str(f.n_strata),
                     T["yes"] if f.significant else T["no"]])
    if rows:
        tbl = ax.table(cellText=rows, colLabels=headers, cellLoc="center", loc="upper center",
                       colWidths=[0.07, 0.20, 0.10, 0.12, 0.11, 0.07, 0.07, 0.09, 0.12])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1, 1.5)
        for (r, c), cell in tbl.get_celld().items():
            if r == 0:
                cell.set_facecolor("#2B6CB0")
                cell.set_text_props(color="white", fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#F0F6FC")
            cell.set_edgecolor("#CBD5E0")
    fig.tight_layout()
    return fig


def figure_methods(result: GeoDetectorResult):
    """PDF 方法说明页。"""
    fig, ax = plt.subplots(figsize=(8.27, 8.0))
    ax.axis("off")
    ax.set_title(T["method"], fontsize=15, fontweight="bold", pad=16)
    y = 0.90
    for line in T["methods"]:
        ax.text(0.07, y, line, fontsize=10.5 if LANG == "zh" else 10,
                color="#1A202C", transform=ax.transAxes, wrap=True)
        y -= 0.062
    y -= 0.05
    ax.text(0.07, y, T["warning"], fontsize=12, fontweight="bold", color="#2B6CB0",
            transform=ax.transAxes)
    y -= 0.05
    for w in (result.warnings or [T["note_empty"]]):
        ax.text(0.09, y, f"· {w}", fontsize=9, color="#4A5568", transform=ax.transAxes)
        y -= 0.035
    return fig


# --------------------------------------------------------------------------
# 统一构建
# --------------------------------------------------------------------------

def build_figures(result: GeoDetectorResult, outdir: str,
                  x_columns: Optional[Dict[str, object]] = None,
                  progress=None) -> "OrderedDict[str, object]":
    """生成全部图并另存 PNG；返回 {名称: Figure} 供 PDF 复用。"""
    os.makedirs(outdir, exist_ok=True)
    figures: "OrderedDict[str, object]" = OrderedDict()

    def add(key, fig, save=True):
        if fig is None:
            return
        figures[key] = fig
        if save and not isinstance(fig, list):
            fig.savefig(os.path.join(outdir, f"{key}.png"), dpi=180, bbox_inches="tight")

    def tick(pct, msg):
        if progress:
            progress(pct, msg)

    tick(0, "绘制封面与摘要")
    add("00_cover", figure_cover(result))
    add("01_summary", figure_summary_table(result))
    tick(15, "绘制 q 值柱状图")
    add("02_q_values", figure_q_values(result))
    tick(30, "绘制交互热力图")
    add("03_interaction", figure_interaction(result))
    tick(48, "绘制生态探测热力图")
    add("04_ecological", figure_ecological(result))
    tick(62, "绘制风险探测热力图")
    for i, fig in enumerate(figure_risk(result), start=1):
        add(f"05_risk_{i}", fig)
    tick(78, "绘制离散化诊断图")
    for i, fig in enumerate(figure_discretization(result, x_columns), start=1):
        add(f"06_discretization_{i}", fig)
    add("99_methods", figure_methods(result))
    tick(100, "图表生成完成")
    return figures


def close_figures(figures) -> None:
    for fig in figures.values():
        # A figure may already have been released by the caller.
        with suppress(Exception):
            plt.close(fig)
