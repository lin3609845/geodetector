# -*- coding: utf-8 -*-
"""无 QGIS 依赖的全流程演示：合成数据 → 离散化 → 四大探测 → Excel/PDF/图表。

运行：python tests/demo_run.py
输出：demo_output/
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import charts, detector, discretize, report  # noqa: E402


def build_demo_data(n=900, seed=2026):
    """构造类空间数据：NDVI 受降水、高程、气温、坡度、土地利用分区影响。"""
    rng = np.random.default_rng(seed)
    lon = rng.uniform(100, 110, n)
    lat = rng.uniform(25, 35, n)
    precip = 600 + 22 * (lon - 105) + rng.normal(0, 90, n)          # 降水
    elev = 200 + 180 * (lat - 25) + rng.normal(0, 180, n)            # 高程
    temp = 28 - 0.75 * (lat - 25) + rng.normal(0, 1.2, n)            # 气温
    slope = rng.exponential(6, n)                                    # 坡度（长尾）
    soil = rng.integers(1, 6, n).astype(float)                        # 土壤类型（类别量）
    y = (0.0018 * precip - 0.0012 * elev + 0.9 * temp
         - 0.12 * slope + 0.7 * soil + rng.normal(0, 1.1, n))
    return y, {
        "降水": precip, "高程": elev, "气温": temp,
        "坡度": slope, "土壤类型": soil,
    }


def main():
    outdir = os.path.join(ROOT, "demo_output")
    os.makedirs(outdir, exist_ok=True)
    y, x = build_demo_data()

    plans = {
        "降水": detector.DiscretizationPlan("natural_breaks", 6),
        "高程": detector.DiscretizationPlan("quantile", 6),
        "气温": detector.DiscretizationPlan("equal_interval", 5),
        "坡度": detector.DiscretizationPlan("geometric_interval", 5),
        "土壤类型": detector.DiscretizationPlan("auto", 5),
    }

    def progress(pct, msg):
        print(f"[{pct:3d}%] {msg}")

    print("=" * 66)
    print("地理探测器一站式工作流 · 演示")
    print("=" * 66)
    result = detector.run_workflow(
        y, x, plans, y_name="NDVI", alpha=0.05,
        source="合成演示数据 (n=900)", progress=progress,
    )
    print("\n--- 因子探测 ---")
    for f in sorted(result.factors, key=lambda z: z.rank):
        print(f"  #{f.rank} {f.name:<8} q={f.q:.4f}  p={f.p_value:.3g}  "
              f"F={f.f_value:.2f}  L={f.n_strata}  {'显著' if f.significant else '不显著'}")
    print("\n--- 离散化方案 ---")
    for nm, d in result.discretizations.items():
        print(f"  {nm:<8} {d.method_label:<16} {d.n_classes} 类  GVF={d.gvf:.4f}  "
              f"断点={[round(b, 2) for b in d.breaks]}")
    if result.interaction:
        print("\n--- 交互探测（部分）---")
        for d in result.interaction.details[:6]:
            print(f"  {d['因子1']} ∩ {d['因子2']}: q={d['q(交互)']:.4f} → {d['交互类型']}")
    for w in result.warnings:
        print(f"  [提示] {w}")

    figs = charts.build_figures(result, outdir, x_columns=x)
    xlsx = report.write_excel(result, os.path.join(outdir, "GeoDetector_报告.xlsx"),
                              chart_images={
                                  "q 值柱状图": os.path.join(outdir, "02_q_values.png"),
                                  "交互热力图": os.path.join(outdir, "03_interaction.png"),
                              })
    pdf = report.write_pdf(result, figs, os.path.join(outdir, "GeoDetector_报告.pdf"))
    report.write_json(result, os.path.join(outdir, "GeoDetector_结果.json"))
    charts.close_figures(figs)

    print("\n--- 输出文件 ---")
    for f in sorted(os.listdir(outdir)):
        p = os.path.join(outdir, f)
        if os.path.isfile(p):
            print(f"  {f:<40} {os.path.getsize(p):>9,} bytes")
    print(f"\nExcel: {xlsx}\nPDF  : {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
