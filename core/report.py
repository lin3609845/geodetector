# -*- coding: utf-8 -*-
"""成果输出：多 Sheet Excel、多页 PDF、CSV 兜底包。

Excel 优先 openpyxl（带原生柱状图 + 条件格式色阶），其次 xlsxwriter；
两者都不可用时退化为逐表 CSV，保证在任何 QGIS 环境都能导出结果。
PDF 用 matplotlib 的 PdfPages，无需 reportlab。
"""
from __future__ import annotations

import csv
import importlib.util
import os
from collections import OrderedDict
from contextlib import suppress
from typing import Dict, List, Optional

import numpy as np

from .detector import (GeoDetectorResult, INTERACTION_TYPES,
                       INTERACTION_DESCRIPTIONS, DIAGONAL_TYPE)
from .charts import T

_ENGINE = None
try:
    import openpyxl  # noqa: F401
    _ENGINE = "openpyxl"
except ImportError:
    _ENGINE = "xlsxwriter" if importlib.util.find_spec("xlsxwriter") else None

HEADER_FILL = "2B6CB0"
ALT_FILL = "F0F6FC"


def excel_engine() -> Optional[str]:
    return _ENGINE


# --------------------------------------------------------------------------
# 表格组装（与 Excel 引擎解耦）
# --------------------------------------------------------------------------

def _v(x):
    """把 numpy 值转成 Excel/CSV 可写的值。"""
    if x is None:
        return None
    if isinstance(x, (np.bool_, bool)):
        return "是" if bool(x) else "否"
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        f = float(x)
        return None if np.isnan(f) else f
    return x


def _matrix_rows(names: List[str], mat, row_labels: Optional[List[str]] = None,
                 title: str = "") -> List[List]:
    m = np.asarray(mat)
    rl = row_labels or [str(i) for i in range(m.shape[0])]
    return [[title] + [str(n) for n in names]] + \
           [[str(rl[i])] + [_v(m[i, j]) for j in range(m.shape[1])]
            for i in range(m.shape[0])]


def build_tables(result: GeoDetectorResult) -> "OrderedDict[str, List[List]]":
    """把所有结果转成 {表名: 二维表}，供 Excel / CSV 共用。"""
    tables: "OrderedDict[str, List[List]]" = OrderedDict()

    # 1 运行参数
    rows = [["参数", "取值"]]
    for k, v in result.params.items():
        rows.append([k, str(v)])
    rows.append(["Y 均值", result.y_summary.get("均值")])
    rows.append(["Y 标准差", result.y_summary.get("标准差")])
    for w in result.warnings:
        rows.append([T["warning"], w])
    tables["01_运行参数"] = rows

    # 2 因子探测
    rows = [["排名", "因子", "q值", "p值", "F值", "df1", "df2",
             "分层数 L", "有效样本 N", "SSW", "SST", "显著性"]]
    for f in sorted(result.factors, key=lambda z: z.rank):
        rows.append([f.rank, f.name, f.q, f.p_value, f.f_value, f.df1, f.df2,
                     f.n_strata, f.n, f.ssw, f.sst, "是" if f.significant else "否"])
    tables["02_因子探测"] = rows

    # 3 离散化方案
    rows = [["因子", "方法", "目标方法", "实际分层数", "有效样本", "缺失样本",
             "GVF拟合优度", "断点", "各层区间", "各层样本数", "备注"]]
    for nm, d in result.discretizations.items():
        rows.append([nm, d.method_label, d.requested_method, d.n_classes,
                     d.n_valid, d.n_missing, d.gvf,
                     " | ".join(f"{b:.6g}" for b in d.breaks),
                     " | ".join(d.intervals),
                     " | ".join(str(c) for c in d.counts),
                     "；".join(d.notes)])
    tables["03_离散化方案"] = rows

    # 4~7 风险探测
    rows = [["因子", "分层号", "区间", "样本数", "Y均值", "Y标准差", "Y方差"]]
    for nm, rf in result.risk.items():
        for i, sid in enumerate(rf.strata_ids):
            rows.append([nm, sid, rf.intervals[i] if i < len(rf.intervals) else "",
                         rf.counts[i], rf.means[i], rf.stds[i], rf.variances[i]])
    tables["04_风险_分层均值"] = rows

    for key, attr, title in [
        ("05_风险_t值", "t_matrix", "Welch t 统计量"),
        ("06_风险_p值", "p_matrix", "双侧 p 值"),
        ("07_风险_显著性", "sig_matrix", f"显著性 (alpha={result.alpha})"),
    ]:
        blocks: List[List] = []
        for nm, rf in result.risk.items():
            mat = np.asarray(getattr(rf, attr))
            labels = [str(s) for s in rf.strata_ids]
            blocks.append([f"【{nm}】{title}"])
            blocks.append(["分层"] + labels)
            for i, lab in enumerate(labels):
                blocks.append([lab] + [_v(mat[i, j]) for j in range(mat.shape[1])])
            blocks.append([])
        tables[key] = blocks

    # 8~9 生态探测
    eco = result.ecological
    if eco is not None:
        f_rows = [["F 值矩阵（H0: 两因子层内方差之和相等）"], ["因子"] + eco.names]
        for i, nm in enumerate(eco.names):
            f_rows.append([nm] + [_v(eco.f_matrix[i, j]) for j in range(len(eco.names))])
        tables["08_生态_F值"] = f_rows
        rows = [["p 值矩阵（双侧 F 检验）"]]
        rows.append(["因子"] + eco.names)
        for i, nm in enumerate(eco.names):
            rows.append([nm] + [_v(eco.p_matrix[i, j]) for j in range(len(eco.names))])
        rows.append([])
        rows.append([f"显著性 (alpha={result.alpha})"])
        rows.append(["因子"] + eco.names)
        for i, nm in enumerate(eco.names):
            rows.append([nm] + ["是" if eco.sig_matrix[i, j] else "否"
                                for j in range(len(eco.names))])
        rows.append([])
        rows.append(["判读提示", "F > 1 表示行因子层内离散更大、解释力更弱；Y=差异显著"])
        tables["09_生态_p值与显著性"] = rows

    # 10~12 交互探测
    inter = result.interaction
    if inter is not None:
        q_rows = [["q(X1∩X2) 矩阵"], ["因子"] + inter.names]
        for i, nm in enumerate(inter.names):
            q_rows.append([nm] + [_v(inter.q_matrix[i, j]) for j in range(len(inter.names))])
        tables["10_交互_q值"] = q_rows
        rows = [["交互作用类型矩阵"]]
        rows.append(["因子"] + inter.names)
        for i, nm in enumerate(inter.names):
            rows.append([nm] + list(inter.type_matrix[i]))
        rows.append([])
        rows.append(["类型", "判据"])
        for t in INTERACTION_TYPES + [DIAGONAL_TYPE]:
            rows.append([t, INTERACTION_DESCRIPTIONS.get(t, "")])
        tables["11_交互_类型"] = rows
        rows = [["因子1", "因子2", "q(因子1)", "q(因子2)", "q1+q2",
                 "q(交互)", "交互类型", "判读说明"]]
        for d in inter.details:
            rows.append([d["因子1"], d["因子2"], d["q(因子1)"], d["q(因子2)"],
                         d["q1+q2"], d["q(交互)"], d["交互类型"], d["判读说明"]])
        tables["12_交互_明细"] = rows

    # 13 数据摘要
    rows = [["统计量", "取值"]]
    for k, v in result.y_summary.items():
        rows.append([k, v])
    rows.append(["因子个数", len(result.factors)])
    for nm, d in result.discretizations.items():
        rows.append([f"[{nm}] 有效/缺失", f"{d.n_valid}/{d.n_missing}"])
    tables["13_数据摘要"] = rows
    return tables


# --------------------------------------------------------------------------
# Excel
# --------------------------------------------------------------------------

def _autofit(ws, max_width: int = 46):
    from openpyxl.utils import get_column_letter
    widths: Dict[int, int] = {}
    for row in ws.iter_rows():
        for cell in row:
            if cell.value is None:
                continue
            s = str(cell.value)
            # 中文按 2 个字符宽度估算
            w = sum(2 if ord(ch) > 127 else 1 for ch in s)
            widths[cell.column] = min(max_width, max(widths.get(cell.column, 8), w + 2))
    for col, w in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = w


def _write_openpyxl(tables, path, result, chart_images: Optional[Dict[str, str]] = None):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.chart import BarChart, Reference

    wb = Workbook()
    wb.remove(wb.active)
    thin = Side(style="thin", color="D6DEE8")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_font = Font(bold=True, color="FFFFFF", size=10)
    head_fill = PatternFill("solid", fgColor=HEADER_FILL)
    alt_fill = PatternFill("solid", fgColor=ALT_FILL)
    title_font = Font(bold=True, color="2B6CB0", size=11)

    for sheet_name, rows in tables.items():
        ws = wb.create_sheet(sheet_name[:31])
        for r, row in enumerate(rows, start=1):
            for c, val in enumerate(row, start=1):
                cell = ws.cell(row=r, column=c, value=_v(val))
                cell.border = border
                cell.alignment = Alignment(vertical="center", wrap_text=False)
                if isinstance(cell.value, float):
                    cell.number_format = "0.000000"
                if r == 1:
                    cell.font = head_font
                    cell.fill = head_fill
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                elif r % 2 == 1:
                    cell.fill = alt_fill
                if c == 1 and isinstance(cell.value, str) and cell.value.startswith("【"):
                    cell.font = title_font
            ws.row_dimensions[r].height = 17
        ws.freeze_panes = "B2"
        _autofit(ws)

        # 条件格式：交互 q 值色阶
        if sheet_name.startswith("10_交互") and result.interaction is not None:
            m = len(result.interaction.names)
            ws.conditional_formatting.add(
                f"B3:{chr(ord('A') + m + 1)}{m + 2}",
                ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF",
                               mid_type="num", mid_value=0.5, mid_color="FFE082",
                               end_type="num", end_value=1, end_color="C62828"),
            )

        # 原生柱状图：因子探测 q 值
        if sheet_name.startswith("02_因子") and result.factors:
            chart = BarChart()
            chart.type = "bar"
            chart.style = 10
            chart.title = "q 值排序"
            chart.y_axis.title = "q"
            chart.x_axis.title = "X"
            data = Reference(ws, min_col=3, min_row=1, max_row=len(result.factors) + 1)
            cats = Reference(ws, min_col=2, min_row=2, max_row=len(result.factors) + 1)
            chart.add_data(data, titles_from_data=True)
            chart.set_categories(cats)
            chart.height, chart.width = 8, 14
            ws.add_chart(chart, "N2")

    # 嵌入 PNG 图表（需要 Pillow，可选）
    if chart_images:
        # Embedding PNGs needs Pillow; without it the workbook is still valid.
        with suppress(Exception):
            from openpyxl.drawing.image import Image as XLImage
            ws = wb.create_sheet("14_图表")
            row = 1
            for title, img_path in chart_images.items():
                if not os.path.exists(img_path):
                    continue
                ws.cell(row=row, column=1, value=title).font = title_font
                img = XLImage(img_path)
                ratio = min(900.0 / max(1.0, img.width), 1.0)
                img.width = int(img.width * ratio)
                img.height = int(img.height * ratio)
                ws.add_image(img, f"A{row + 1}")
                row += 28
    wb.save(path)


def _write_xlsxwriter(tables, path, result):
    import xlsxwriter
    wb = xlsxwriter.Workbook(path)
    head = wb.add_format({"bold": True, "font_color": "white", "bg_color": "#" + HEADER_FILL,
                          "border": 1, "border_color": "#D6DEE8"})
    alt = wb.add_format({"bg_color": "#" + ALT_FILL, "border": 1, "border_color": "#D6DEE8"})
    plain = wb.add_format({"border": 1, "border_color": "#D6DEE8"})
    for sheet_name, rows in tables.items():
        ws = wb.add_worksheet(sheet_name[:31])
        ws.freeze_panes(1, 1)
        for r, row in enumerate(rows):
            for c, val in enumerate(row):
                fmt = head if r == 0 else (alt if r % 2 == 0 else plain)
                v = _v(val)
                if v is None:
                    ws.write_blank(r, c, None, fmt)
                elif isinstance(v, (int, float)):
                    ws.write_number(r, c, v, fmt)
                else:
                    ws.write_string(r, c, str(v), fmt)
        ws.set_column(0, 0, 22)
        ws.set_column(1, 20, 18)
    wb.close()


def _write_csv_bundle(tables, path, outdir: str) -> str:
    folder = os.path.join(outdir, "csv_tables")
    os.makedirs(folder, exist_ok=True)
    for name, rows in tables.items():
        with open(os.path.join(folder, f"{name}.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            for row in rows:
                w.writerow(["" if _v(v) is None else _v(v) for v in row])
    return folder


def write_excel(result: GeoDetectorResult, path: str,
                chart_images: Optional[Dict[str, str]] = None) -> str:
    """写出多 Sheet 报告，返回实际生成的文件/目录路径。"""
    tables = build_tables(result)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if _ENGINE == "openpyxl":
        _write_openpyxl(tables, path, result, chart_images)
        return path
    if _ENGINE == "xlsxwriter":
        _write_xlsxwriter(tables, path, result)
        return path
    return _write_csv_bundle(tables, path, os.path.dirname(os.path.abspath(path)))


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------

def write_pdf(result: GeoDetectorResult, figures, path: str) -> str:
    """多页 PDF：封面、摘要、q 柱状图、交互热力图、生态/风险/离散化、方法说明。"""
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ordered = []
    for key in ["00_cover", "01_summary", "02_q_values", "03_interaction",
                "04_ecological", "99_methods"]:
        if key in figures:
            ordered.append((key, figures[key]))
    for key, fig in figures.items():
        if key not in dict(ordered):
            ordered.append((key, fig))
    with PdfPages(path) as pdf:
        for key, fig in ordered:
            pdf.savefig(fig, bbox_inches="tight")
            d = pdf.infodict()
            d["Title"] = "GeoDetector One-Stop Report"
            d["Subject"] = f"Y={result.y_name}, N={result.n}, alpha={result.alpha}"
            d["Keywords"] = "geodetector q-statistic interaction risk ecological"
    return path


def write_json(result: GeoDetectorResult, path: str) -> None:
    """轻量 JSON 结果（便于二次开发/自动化）。"""
    import json
    payload = {
        "params": result.params,
        "y_summary": result.y_summary,
        "warnings": result.warnings,
        "factors": [
            {"name": f.name, "q": f.q, "p": f.p_value, "F": f.f_value,
             "df": [f.df1, f.df2], "L": f.n_strata, "N": f.n,
             "significant": f.significant, "rank": f.rank}
            for f in result.factors
        ],
        "discretization": {k: v.to_dict() for k, v in result.discretizations.items()},
        "interaction": (result.interaction.details if result.interaction else []),
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
