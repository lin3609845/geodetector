# -*- coding: utf-8 -*-
"""后台计算线程：主线程取数 → 后台纯 numpy 计算 → 主线程刷新 UI。"""
from __future__ import annotations

import os
import traceback

import numpy as np

from qgis.PyQt.QtCore import QThread, pyqtSignal

from .core import charts, detector, report


class DetectorWorker(QThread):
    """在独立线程完成探测、出图与报告，避免 QGIS 界面卡死。"""

    progressed = pyqtSignal(int, str)
    succeeded = pyqtSignal(object, dict)
    failed = pyqtSignal(str, str)
    cancelled = pyqtSignal()

    def __init__(self, dataset, plans: dict, options: dict, outdir: str, parent=None):
        super().__init__(parent)
        self.dataset = dataset
        self.plans = plans
        self.options = options
        self.outdir = outdir
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def _tick(self, pct: int, msg: str):
        if self._cancelled:
            raise detector.Cancelled()
        self.progressed.emit(int(max(0, min(100, pct))), str(msg))

    def run(self):  # noqa: C901
        try:
            os.makedirs(self.outdir, exist_ok=True)
            self._tick(0, "启动后台计算线程")

            def calc_progress(pct, msg):
                self._tick(int(pct * 0.55), msg)

            result = detector.run_workflow(
                self.dataset.y,
                self.dataset.x,
                self.plans,
                y_name=self.options.get("y_name", "Y"),
                alpha=self.options.get("alpha", 0.05),
                source=self.dataset.source,
                do_risk=self.options.get("do_risk", True),
                do_ecological=self.options.get("do_ecological", True),
                do_interaction=self.options.get("do_interaction", True),
                progress=calc_progress,
            )

            def chart_progress(pct, msg):
                self._tick(55 + int(pct * 0.25), msg)

            # 诊断图只展示真正参与计算的行（与探测器保持一致）
            valid = np.isfinite(np.asarray(self.dataset.y, dtype=float).ravel())
            x_for_charts = {
                k: np.asarray(v, dtype=float).ravel()[valid]
                for k, v in self.dataset.x.items()
            }
            self._tick(55, "生成图表")
            figures = charts.build_figures(
                result, self.outdir, x_columns=x_for_charts,
                progress=chart_progress,
            )

            pngs = {k: os.path.join(self.outdir, k + ".png") for k in figures}
            self._tick(82, "写出多 Sheet Excel 报告")
            chart_images = {
                "q 值柱状图": pngs.get("02_q_values", ""),
                "交互热力图": pngs.get("03_interaction", ""),
                "生态探测热力图": pngs.get("04_ecological", ""),
            }
            chart_images = {k: v for k, v in chart_images.items() if v and os.path.exists(v)}
            excel_path = report.write_excel(
                result, os.path.join(self.outdir, "GeoDetector_报告.xlsx"), chart_images)

            self._tick(92, "生成多页 PDF 报告")
            pdf_path = report.write_pdf(
                result, figures, os.path.join(self.outdir, "GeoDetector_报告.pdf"))
            json_path = os.path.join(self.outdir, "GeoDetector_结果.json")
            report.write_json(result, json_path)
            charts.close_figures(figures)

            paths = {
                "outdir": self.outdir,
                "excel": excel_path,
                "pdf": pdf_path,
                "json": json_path,
                "q_png": pngs.get("02_q_values", ""),
                "interaction_png": pngs.get("03_interaction", ""),
                "pngs": [p for p in pngs.values() if p and os.path.exists(p)],
            }
            self._tick(100, "全部完成")
            self.succeeded.emit(result, paths)
        except detector.Cancelled:
            self.cancelled.emit()
        except Exception as exc:  # pragma: no cover - 运行期保护
            self.failed.emit(str(exc), traceback.format_exc())
