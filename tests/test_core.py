# -*- coding: utf-8 -*-
"""核心算法单元测试（不依赖 QGIS，可直接 python -m unittest 运行）。"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import stats, discretize, detector, charts, report  # noqa: E402


def make_dataset(n=400, seed=11):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.uniform(0, 100, n)
    x3 = rng.exponential(2, n)
    x4 = rng.integers(1, 6, n).astype(float)
    y = 3.0 * x1 + 0.03 * x2 ** 2 + np.sin(x3) + rng.normal(0, 0.6, n)
    return y, {"X1": x1, "X2": x2, "X3": x3, "X4": x4}


class TestStats(unittest.TestCase):
    def test_f_tail_matches_table(self):
        # F_{0.05}(2,10) = 4.1028
        self.assertAlmostEqual(stats.f_sf(4.1028, 2, 10), 0.05, places=4)
        self.assertAlmostEqual(stats.f_cdf(4.1028, 2, 10), 0.95, places=4)

    def test_t_tail_matches_table(self):
        # t_{0.025,10} = 2.228
        self.assertAlmostEqual(stats.t_two_sided_p(2.228, 10), 0.05, places=4)
        self.assertAlmostEqual(stats.t_two_sided_p(0.0, 10), 1.0, places=8)

    def test_f_symmetry(self):
        self.assertAlmostEqual(stats.f_sf(1.0, 5, 5), 0.5, places=8)
        self.assertAlmostEqual(stats.f_two_sided_p(1.0, 7, 7), 1.0, places=8)


class TestDiscretize(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.v = np.concatenate([rng.normal(0, 0.4, 120),
                                 rng.normal(5, 0.5, 120),
                                 rng.normal(12, 0.8, 120)])

    def test_all_methods(self):
        for m in discretize.METHOD_KEYS:
            d = discretize.discretize(self.v, "X", m, 5, "1,4,8")
            self.assertGreaterEqual(d.n_classes, 2, m)
            self.assertEqual(d.labels.shape, self.v.shape, m)
            self.assertEqual(int((d.labels < 0).sum()), 0, m)
            self.assertEqual(sum(d.counts), d.n_valid, m)
            self.assertEqual(len(d.intervals), d.n_classes, m)
            self.assertEqual(d.n_classes, int(d.labels.max()) + 1, m)
            self.assertTrue(0.0 <= d.gvf <= 1.0, m)
            self.assertEqual(len(d.breaks), len(set(d.breaks)), m)

    def test_missing_and_constant(self):
        v = self.v.copy()
        v[::17] = np.nan
        d = discretize.discretize(v, "X", "quantile", 4)
        self.assertEqual(int((d.labels < 0).sum()), int(np.isnan(v).sum()))
        c = discretize.discretize(np.full(20, 3.0), "X", "auto", 4)
        self.assertEqual(c.n_classes, 1)
        self.assertEqual(c.kind, "constant")

    def test_jenks_beats_quantile_on_clustered_data(self):
        a = discretize.discretize(self.v, "X", "natural_breaks", 3)
        b = discretize.discretize(self.v, "X", "quantile", 3)
        self.assertGreaterEqual(a.gvf, b.gvf - 1e-9)

    def test_manual_breaks(self):
        d = discretize.discretize(self.v, "X", "manual", 5, "1, 4, 8")
        self.assertEqual(d.method, "manual")
        self.assertGreaterEqual(d.n_classes, 2)
        with self.assertRaises(ValueError):
            discretize.discretize(self.v, "X", "manual", 5, "1, abc")


class TestDetector(unittest.TestCase):
    def test_q_perfect_and_null(self):
        y = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=float)
        lab = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
        st = detector.strata_statistics(y, lab)
        self.assertAlmostEqual(st.q, 1.0, places=10)
        lab2 = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
        self.assertAlmostEqual(detector.strata_statistics(y, lab2).q, 0.0, places=10)

    def test_q_equals_anova_eta_squared(self):
        rng = np.random.default_rng(5)
        y = rng.normal(0, 2, 90)
        lab = np.repeat(np.arange(3), 30)
        st = detector.strata_statistics(y, lab)
        grand = y.mean()
        ssb = sum(len(y[lab == h]) * (y[lab == h].mean() - grand) ** 2 for h in range(3))
        sst = ((y - grand) ** 2).sum()
        self.assertAlmostEqual(st.q, ssb / sst, places=10)

    def test_factor_pvalue(self):
        rng = np.random.default_rng(21)
        x1 = rng.normal(0, 1, 300)
        y = 2.5 * x1 + rng.normal(0, 0.5, 300)
        d = discretize.discretize(x1, "X1", "quantile", 5)
        f = detector.factor_detector(y, d.labels, "X1", 0.05)
        self.assertIsNotNone(f)
        self.assertGreater(f.q, 0.5)
        self.assertLess(f.p_value, 0.05)
        self.assertEqual(f.df1, f.n_strata - 1)
        self.assertEqual(f.df2, f.n - f.n_strata)

    def test_interaction_diagonal_equals_single_q(self):
        y, cols = make_dataset(250)
        labs = {k: discretize.discretize(v, k, "quantile", 4).labels for k, v in cols.items()}
        inter = detector.interaction_detector(y, labs)
        for i, nm in enumerate(inter.names):
            self.assertAlmostEqual(inter.q_matrix[i, i], inter.q_single[nm], places=10)

    def test_interaction_classification(self):
        c = detector.classify_interaction
        self.assertEqual(c(0.2, 0.4, 0.1), "非线性减弱")
        self.assertEqual(c(0.2, 0.4, 0.3), "单因子非线性减弱")
        self.assertEqual(c(0.2, 0.4, 0.5), "双因子增强")
        self.assertEqual(c(0.2, 0.4, 0.6), "独立")
        self.assertEqual(c(0.2, 0.4, 0.7), "非线性增强")

    def test_missing_rows_are_dropped_per_factor(self):
        y, cols = make_dataset(200)
        x = cols.copy()
        x["X2"] = x["X2"].copy()
        x["X2"][::9] = np.nan
        plans = {k: detector.DiscretizationPlan("quantile", 4) for k in x}
        r = detector.run_workflow(y, x, plans, y_name="Y")
        d = r.discretizations["X2"]
        self.assertGreater(d.n_missing, 0)
        f2 = next(f for f in r.factors if f.name == "X2")
        f1 = next(f for f in r.factors if f.name == "X1")
        self.assertLess(f2.n, f1.n)

    def test_full_workflow(self):
        y, x = make_dataset()
        plans = {
            "X1": detector.DiscretizationPlan("natural_breaks", 6),
            "X2": detector.DiscretizationPlan("quantile", 5),
            "X3": detector.DiscretizationPlan("kmeans", 4),
            "X4": detector.DiscretizationPlan("auto", 5),
        }
        r = detector.run_workflow(y, x, plans, y_name="NDVI", alpha=0.05, source="unittest")
        self.assertEqual(len(r.factors), 4)
        self.assertEqual(len(r.risk), 4)
        self.assertIsNotNone(r.ecological)
        self.assertIsNotNone(r.interaction)
        self.assertEqual(r.interaction.q_matrix.shape, (4, 4))
        ranks = [f.rank for f in r.factors]
        self.assertEqual(sorted(ranks), [1, 2, 3, 4])
        self.assertEqual(r.factors[0].q, max(f.q for f in r.factors)) if ranks[0] == 1 else None


class TestOutputs(unittest.TestCase):
    def test_excel_pdf_png_json(self):
        y, x = make_dataset(220)
        plans = {k: detector.DiscretizationPlan("quantile", 4) for k in x}
        r = detector.run_workflow(y, x, plans, y_name="Y", source="unittest")
        with tempfile.TemporaryDirectory() as td:
            figs = charts.build_figures(r, td, x_columns=x)
            self.assertGreaterEqual(len(figs), 6)
            for key in ("02_q_values", "03_interaction", "00_cover"):
                self.assertTrue(os.path.exists(os.path.join(td, key + ".png")), key)
            xlsx = os.path.join(td, "report.xlsx")
            path = report.write_excel(r, xlsx, chart_images={
                "q 值柱状图": os.path.join(td, "02_q_values.png"),
                "交互热力图": os.path.join(td, "03_interaction.png"),
            })
            pdf = os.path.join(td, "report.pdf")
            report.write_pdf(r, figs, pdf)
            js = os.path.join(td, "result.json")
            report.write_json(r, js)
            self.assertTrue(os.path.exists(path), path)
            self.assertTrue(os.path.getsize(pdf) > 5000)
            with open(pdf, "rb") as fh:
                self.assertEqual(fh.read(4), b"%PDF")
            self.assertTrue(os.path.getsize(js) > 100)
            if path.endswith(".xlsx"):
                import openpyxl
                wb = openpyxl.load_workbook(path)
                self.assertGreaterEqual(len(wb.sheetnames), 10)
                self.assertIn("02_因子探测", wb.sheetnames)
                self.assertIn("10_交互_q值", wb.sheetnames)
                wb.close()
            charts.close_figures(figs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
