# -*- coding: utf-8 -*-
"""在真实 QGIS Python 环境里把插件完整跑一遍（headless / offscreen 小样本试跑）。

运行方式（Windows + QGIS 3.44 LTR）::

    "C:\\Program Files\\QGIS 3.44.14\\bin\\python-qgis-ltr.bat" tests/qgis_smoke.py

脚本会：
  1. 初始化真实 QgsApplication（Qt5 / offscreen），加载插件；
  2. 造 60 条要素的内存矢量层（含 NULL、字符串数值等边界值）；
  3. 程序化驱动对话框：选图层/字段 → 读取数据 → 设离散化 → 一键运行；
  4. 等待真实 QThread 完成，核验 Excel/PDF/PNG/JSON 与结果预览；
  5. 用 GDAL 造同网格 + 异分辨率小 GeoTIFF，验证栅格读取/重采样并再跑一次；
  6. 输出界面截图、运行日志与 smoke_result.json。
"""
from __future__ import annotations

import json
import os
import re
import sys
from contextlib import suppress

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "0")
# offscreen 平台默认找不到字体目录，显式指向 Windows 字体，保证界面截图中文可读
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN_ROOT = os.path.dirname(HERE)          # .../geodetector
WORKSPACE = os.path.dirname(PLUGIN_ROOT)     # 工作区根目录
sys.path.insert(0, WORKSPACE)
sys.path.insert(0, PLUGIN_ROOT)

OUT = os.path.join(WORKSPACE, "qgis_smoke_output")
OUT_VEC = os.path.join(OUT, "vector")
OUT_RAS = os.path.join(OUT, "raster")
RASTER_DATA = os.path.join(OUT, "_raster_data")
for d in (OUT, OUT_VEC, OUT_RAS, RASTER_DATA):
    os.makedirs(d, exist_ok=True)

CHECKS = []
MESSAGES = []


def check(ok: bool, label: str, detail: str = ""):
    CHECKS.append({"ok": bool(ok), "label": label, "detail": str(detail)[:400]})
    print(("[PASS] " if ok else "[FAIL] ") + label +
          (("  |  " + str(detail)[:220]) if detail else ""), flush=True)
    return bool(ok)


def section(title):
    print("\n" + "=" * 72 + "\n" + title + "\n" + "=" * 72, flush=True)


# --------------------------------------------------------------------------
# 1. 真实 QGIS 应用
# --------------------------------------------------------------------------
section("1. 初始化真实 QgsApplication（QGIS 自带 Python / Qt5 offscreen）")

from qgis.PyQt.QtCore import Qt, QEventLoop, QTimer, QT_VERSION_STR  # noqa: E402
from qgis.PyQt.QtGui import QFont, QFontDatabase  # noqa: E402
from qgis.PyQt.QtWidgets import (QApplication, QMessageBox as RealQMB, QWidget)  # noqa: E402
from qgis.core import (  # noqa: E402
    NULL, QgsApplication, QgsFeature, QgsGeometry, QgsPointXY, QgsProject,
    QgsRasterLayer, QgsVectorLayer, Qgis,
)

prefix = os.path.normpath(os.environ.get("QGIS_PREFIX_PATH", ""))
if not prefix or not os.path.isdir(prefix):
    prefix = r"C:\Program Files\QGIS 3.44.14\apps\qgis-ltr"
QgsApplication.setPrefixPath(prefix, True)
app = QgsApplication([], True)
app.initQgis()
# Offscreen builds need an explicit CJK font; desktop QGIS uses system fonts.
with suppress(Exception):
    _fams = set(QFontDatabase().families())
    _cjk = next((f for f in ("Microsoft YaHei", "SimHei", "DengXian",
                             "Noto Sans CJK SC", "SimSun") if f in _fams), None)
    if _cjk:
        app.setFont(QFont(_cjk, 9))
check(True, "QgsApplication 初始化",
      "QGIS %s / Python %s / Qt %s" %
      (Qgis.QGIS_VERSION, sys.version.split()[0], QT_VERSION_STR))
check(bool(QgsProject.instance()), "QgsProject 单例可用")


# 避免模态弹窗阻塞 headless 事件循环：替换 dialog 模块里的 QMessageBox 引用
class FakeQMessageBox:
    class StandardButton:
        Yes = RealQMB.StandardButton.Yes
        No = RealQMB.StandardButton.No

    @staticmethod
    def _rec(kind, args):
        MESSAGES.append({"kind": kind, "text": str(args[2]) if len(args) > 2 else str(args)})

    @staticmethod
    def information(*a, **k):
        FakeQMessageBox._rec("information", a)

    @staticmethod
    def warning(*a, **k):
        FakeQMessageBox._rec("warning", a)

    @staticmethod
    def critical(*a, **k):
        FakeQMessageBox._rec("critical", a)

    @staticmethod
    def question(*a, **k):
        return FakeQMessageBox.StandardButton.Yes


import geodetector.dialog as dialog_mod  # noqa: E402
dialog_mod.QMessageBox = FakeQMessageBox

# --------------------------------------------------------------------------
# 2. 造小样本矢量图层
# --------------------------------------------------------------------------
section("2. 构造 60 条要素的内存矢量小样本（含 NULL / 字符串数值边界）")

import numpy as np  # noqa: E402

N = 60
rng = np.random.default_rng(20261204)
x1 = rng.normal(0, 1, N)
x2 = rng.normal(0, 1, N)
x3 = rng.normal(0, 1, N)
x4 = rng.normal(0, 1, N)
y = 3.0 * x1 + 1.2 * x2 ** 2 + 0.25 * x4 + rng.normal(0, 0.6, N)

URI = ("Point?crs=EPSG:4326&field=id:integer&field=Y:double"
       "&field=X1:double&field=X2:double&field=X3:double&field=X4:double")
vec = QgsVectorLayer(URI, "试跑_矢量小样本", "memory")
check(vec.isValid(), "内存矢量层有效", vec.name())

feats = []
for i in range(N):
    f = QgsFeature(vec.fields())
    f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(100 + i * 0.001, 30 + i * 0.001)))
    attrs = [i + 1, float(y[i]), float(x1[i]), float(x2[i]),
             float(x3[i]), float(x4[i])]
    if i == 5:
        attrs[1] = NULL                 # Y 缺失 → 整行剔除
    if i == 10:
        attrs[5] = NULL                 # X4 缺失 → 按因子剔除
    if i == 12:
        attrs[5] = "1.75"               # 字符串数值 → _to_float 转换
    f.setAttributes(attrs)
    feats.append(f)
ok, _ = vec.dataProvider().addFeatures(feats)
vec.updateExtents()
QgsProject.instance().addMapLayer(vec)
check(ok and vec.featureCount() == N, "写入要素", "%d 条" % vec.featureCount())

from geodetector.core import data_io, report, stats  # noqa: E402

numfields = data_io.numeric_fields(vec)
check("Y" in numfields and all(f"X{i}" in numfields for i in range(1, 5)),
      "PyQGIS 数值字段识别", ", ".join(numfields))
check(data_io._HAS_QGIS, "data_io 已挂载真实 PyQGIS", "")

# 关键：真实 QGIS 环境带 scipy/openpyxl，验证之前未走过的快速路径
check(stats.has_scipy(), "scipy 快速分布函数路径已启用")
v_fast = stats.f_sf(4.1028, 2, 10)
saved = stats._scipy_stats
stats._scipy_stats = None
v_beta = stats.f_sf(4.1028, 2, 10)
stats._scipy_stats = saved
check(abs(v_fast - v_beta) < 1e-9,
      "scipy 路径与内置 Beta 兜底一致",
      f"F(2,10)=4.1028 → scipy {v_fast:.8f} / Beta {v_beta:.8f}")
check("openpyxl" in (report.excel_engine() or ""), "Excel 引擎",
      report.excel_engine())

# --------------------------------------------------------------------------
# 3. 插件 + 对话框
# --------------------------------------------------------------------------
section("3. 实例化插件与对话框（真实 Qt Widgets）")


class IfaceStub:
    """替代 QgisInterface：只提供插件用到的菜单/工具栏/主窗口接口。"""

    def __init__(self, mw):
        self._mw = mw
        self.menu = []
        self.toolbar = []

    def mainWindow(self):
        return self._mw

    def addPluginToMenu(self, name, action):
        self.menu.append((name, action.text()))

    def addToolBarIcon(self, action):
        self.toolbar.append(action.text())

    def removePluginMenu(self, name, action):
        self.menu = [m for m in self.menu if m[1] != action.text()]

    def removeToolBarIcon(self, action):
        self.toolbar = [t for t in self.toolbar if t != action.text()]


main_window = QWidget()
main_window.setWindowTitle("QGIS 主窗口（试跑桩）")
iface = IfaceStub(main_window)

from geodetector import classFactory  # noqa: E402
plugin = classFactory(iface)
plugin.initGui()
check(plugin.action is not None and len(iface.menu) == 1 and len(iface.toolbar) == 1,
      "initGui 注册菜单与工具栏", str(iface.menu))
plugin.run()
dlg = plugin.dialog
check(dlg is not None and isinstance(dlg, QWidget), "classFactory → run() 打开对话框")
check(dlg.tabs.count() == 5, "五个步骤页签",
      " / ".join(dlg.tabs.tabText(i) for i in range(dlg.tabs.count())))
dlg.show()
dlg.resize(1020, 780)
QApplication.processEvents()
check(True, "依赖自检标签", dlg.dep_label.text().replace("\n", " | "))


# --------------------------------------------------------------------------
# 工具：等待后台 QThread
# --------------------------------------------------------------------------
def wait_worker(dialog, timeout_ms=240000):
    loop = QEventLoop()
    timer = QTimer()
    timer.setSingleShot(True)
    state = {"r": None}

    def _ok(result, paths):
        state["r"] = ("ok", paths)
        loop.quit()

    def _fail(msg, tb):
        state["r"] = ("fail", msg, tb)
        loop.quit()

    def _cancel():
        state["r"] = ("cancelled",)
        loop.quit()

    w = dialog.worker
    w.succeeded.connect(_ok)
    w.failed.connect(_fail)
    w.cancelled.connect(_cancel)
    timer.timeout.connect(loop.quit)
    timer.start(timeout_ms)
    loop.exec()
    timer.stop()
    return state["r"] or ("timeout",)


def pdf_pages(path):
    d = open(path, "rb").read()
    return len(re.findall(rb"/Type\s*/Page[^s]", d))


def verify_outputs(dialog, label, expect_factors):
    paths = dialog.last_paths
    res = dialog.last_result
    check(res is not None, f"[{label}] 结果对象已回填")
    if res is None:
        return
    check(len(res.factors) == expect_factors, f"[{label}] 因子探测数量",
          f"{len(res.factors)} 个： " + ", ".join(
              f"{f.name} q={f.q:.4f} p={f.p_value:.3g}" for f in res.factors))
    check(all(0.0 <= f.q <= 1.0 for f in res.factors), f"[{label}] q 值均在 [0,1]")
    check(res.risk is not None and res.ecological is not None
          and res.interaction is not None,
          f"[{label}] 风险/生态/交互探测均已生成",
          f"交互矩阵 {res.interaction.q_matrix.shape}")
    check(dialog.factor_preview.rowCount() == expect_factors,
          f"[{label}] UI 结果表已刷新")
    pm = dialog.preview_img_q.pixmap()
    check(pm is not None and not pm.isNull(), f"[{label}] UI 预览图已加载 QPixmap",
          f"{pm.width()}x{pm.height()}" if pm is not None else "无")
    file_checks = [
        ("excel", "Excel"), ("pdf", "PDF"), ("json", "JSON"),
        ("q_png", "q 值柱状图"), ("interaction_png", "交互热力图"),
    ]
    for key, desc in file_checks:
        p = paths.get(key, "")
        check(bool(p) and os.path.exists(p) and os.path.getsize(p) > 0,
              f"[{label}] {desc} 文件", f"{os.path.basename(p)} "
              f"({os.path.getsize(p) if p and os.path.exists(p) else 0} B)")
    xp = paths.get("excel", "")
    if xp and os.path.exists(xp) and xp.lower().endswith(".xlsx"):
        import openpyxl
        wb = openpyxl.load_workbook(xp, read_only=True)
        names = list(wb.sheetnames)
        wb.close()
        check(len(names) >= 13, f"[{label}] Excel 工作表数",
              f"{len(names)} 个： " + ", ".join(names[:6]) + " …")
    pp = paths.get("pdf", "")
    if pp and os.path.exists(pp):
        check(pdf_pages(pp) >= 5, f"[{label}] PDF 页数", f"{pdf_pages(pp)} 页")
    check(len(paths.get("pngs", [])) >= 8, f"[{label}] PNG 图表数",
          f"{len(paths.get('pngs', []))} 张")
    with open(os.path.join(OUT, f"run_log_{label}.txt"), "w", encoding="utf-8") as fh:
        fh.write(dialog.log.toPlainText())
    errs = [m for m in MESSAGES if m["kind"] in ("warning", "critical")]
    check(not errs, f"[{label}] 无错误弹窗", str(errs)[:200])


def snap(dialog, name):
    try:
        QApplication.processEvents()
        p = os.path.join(OUT, name)
        check(dialog.grab().save(p), f"界面截图 {name}")
    except Exception as exc:
        print(f"[WARN] 截图失败（不影响功能验证）：{exc}", flush=True)


# --------------------------------------------------------------------------
# 4. 矢量：程序化点选 → 读取 → 离散化 → 一键运行
# --------------------------------------------------------------------------
section("4. 矢量全流程：界面点选 → 读取数据 → 自动离散化 → 一键运行")

dlg.rb_vector.setChecked(True)
dlg.vec_layer_combo.setLayer(vec)
dlg.y_field_combo.setField("Y")
for i in range(dlg.x_list.count()):
    it = dlg.x_list.item(i)
    if it.text() in ("X1", "X2", "X3", "X4"):
        it.setCheckState(Qt.CheckState.Checked)
picked = dlg._checked_x_fields()
check(picked == ["X1", "X2", "X3", "X4"], "字段勾选状态", ", ".join(picked))
dlg.global_method.setCurrentIndex(max(0, dlg.global_method.findData("natural_breaks")))
dlg.global_k.setValue(4)
snap(dlg, "ui_01_数据页.png")

dlg.btn_load.click()
QApplication.processEvents()
ds = dlg.dataset
check(ds is not None, "点击「读取数据并预览」成功")
if ds is None:
    print(dlg.log.toPlainText(), flush=True)
    raise RuntimeError("矢量数据读取失败，终止试跑")
check(ds.n == N and len(ds.x) == 4, "真实 PyQGIS 属性表读取",
      ds.describe() + f"，Y 有效 {int(np.isfinite(ds.y).sum())} 个")
check(int(np.isfinite(ds.y).sum()) == N - 1, "Y 的 NULL 被识别为 NaN")
check(int(np.isfinite(ds.x["X4"]).sum()) == N - 1,
      "X4 的 NULL 被识别为 NaN")
check(abs(ds.x["X4"][12] - 1.75) < 1e-9, "字符串数值 '1.75' 被正确转换",
      f"实际 {ds.x['X4'][12]}")
check(dlg.disc_table.rowCount() == 4, "离散化表自动生成 4 行")
snap(dlg, "ui_02_离散化页.png")

dlg.chk_timestamp.setChecked(False)
dlg.out_dir.setText(OUT_VEC)
dlg.spin_alpha.setValue(0.05)
dlg.chk_risk.setChecked(True)
dlg.chk_eco.setChecked(True)
dlg.chk_inter.setChecked(True)
plans = dlg._collect_plans()
check(all(p.method == "natural_breaks" and p.n_classes == 4 for p in plans.values()),
      "离散化方案收集", str({k: (v.method, v.n_classes) for k, v in plans.items()}))

dlg._run()
check(dlg.worker is not None and dlg.worker.isRunning(), "后台 QThread 已启动")
state = wait_worker(dlg)
check(state[0] == "ok", "后台线程完成", str(state)[:300])
if state[0] != "ok":
    print(dlg.log.toPlainText(), flush=True)
    raise RuntimeError("矢量工作流运行失败：" + str(state)[:500])
verify_outputs(dlg, "vector", 4)
snap(dlg, "ui_05_结果预览页.png")

vec_res = dlg.last_result
vec_outdir = dlg.last_paths.get("outdir", OUT_VEC)
vec_top = sorted(vec_res.factors, key=lambda z: z.rank)[0]
check(vec_top.name == "X1", "主导因子符合构造（Y=3·X1+…）",
      f"#{vec_top.rank} {vec_top.name} q={vec_top.q:.4f}")

# --------------------------------------------------------------------------
# 5. 栅格：GDAL 直读 + 不同分辨率重采样
# --------------------------------------------------------------------------
section("5. 栅格小样本：同网格 GDAL 直读 / 异分辨率自动重采样")

from osgeo import gdal, osr  # noqa: E402

gdal.UseExceptions()
ry = 20
xc = rng.normal(0, 1, (ry, ry))
noise = rng.normal(0, 0.4, (ry, ry))
y_ras = 2.5 * xc + noise
x1_ras = xc.copy()
x1_ras[0, 0] = -9999.0                       # NoData 掩膜
x2_ras = xc.reshape(ry // 2, 2, ry // 2, 2).mean(axis=(1, 3))  # 10×10 下采样

GT20 = (100.0, 0.01, 0.0, 30.0, 0.0, -0.01)
GT10 = (100.0, 0.02, 0.0, 30.0, 0.0, -0.02)


def write_tif(path, arr, gt):
    ds = gdal.GetDriverByName("GTiff").Create(
        path, arr.shape[1], arr.shape[0], 1, gdal.GDT_Float32)
    ds.SetGeoTransform(gt)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    ds.SetProjection(srs.ExportToWkt())
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(-9999.0)
    band.WriteArray(arr.astype(np.float32))
    ds = None


p_y = os.path.join(RASTER_DATA, "Y_20x20.tif")
p_x1 = os.path.join(RASTER_DATA, "X1_20x20.tif")
p_x2 = os.path.join(RASTER_DATA, "X2_10x10.tif")
write_tif(p_y, y_ras, GT20)
write_tif(p_x1, x1_ras, GT20)
write_tif(p_x2, x2_ras, GT10)
check(all(os.path.exists(p) for p in (p_y, p_x1, p_x2)), "生成 3 张小 GeoTIFF")

lyr_y = QgsRasterLayer(p_y, "RY_Y")
lyr_x1 = QgsRasterLayer(p_x1, "RX1_同网格")
lyr_x2 = QgsRasterLayer(p_x2, "RX2_异分辨率")
for lyr in (lyr_y, lyr_x1, lyr_x2):
    QgsProject.instance().addMapLayer(lyr)
raster_layers = (lyr_y, lyr_x1, lyr_x2)
layer_desc = ", ".join(
    "%s:%sx%s" % (layer.name(), layer.width(), layer.height())
    for layer in raster_layers
)
check(all(layer.isValid() for layer in raster_layers), "QgsRasterLayer 有效", layer_desc)
check(len(data_io.raster_bands(lyr_y)) == 1, "波段枚举",
      str(data_io.raster_bands(lyr_y)))

dlg.rb_raster.setChecked(True)
dlg._refresh_raster_table()
check(dlg.raster_table.rowCount() == 3, "栅格波段表列出 3 行",
      f"rowCount={dlg.raster_table.rowCount()}")
dlg.ras_y_layer.setLayer(lyr_y)
dlg._refresh_y_bands()
dlg.ras_y_band.setCurrentIndex(0)
for chk, name_edit, lyr, bcombo in dlg._raster_rows:
    chk.setChecked(lyr.name() in ("RX1_同网格", "RX2_异分辨率"))
specs = dlg._checked_raster_specs()
check(len(specs) == 2, "勾选 2 个 X 波段",
      ", ".join(f"{s[0]}:{s[1].width()}x{s[1].height()}" for s in specs))

dlg.btn_load.click()
QApplication.processEvents()
rds = dlg.dataset
check(rds is not None, "点击「读取数据并预览」读取栅格成功")
if rds is None:
    print(dlg.log.toPlainText(), flush=True)
    raise RuntimeError("栅格数据读取失败，终止试跑")
check(len(rds.x) == 2 and rds.n == 400, "公共网格像元数",
      f"N={rds.n}，X={list(rds.x)}")
check(any("重采样" in w for w in rds.warnings), "检测到网格不一致并自动重采样",
      " | ".join(rds.warnings))
check(int(np.isfinite(rds.x[list(rds.x)[0]]).sum()) == 399,
      "NoData(-9999) 被掩膜为 NaN")

dlg.global_method.setCurrentIndex(max(0, dlg.global_method.findData("quantile")))
dlg.global_k.setValue(4)
dlg._build_disc_table()
dlg.out_dir.setText(OUT_RAS)
dlg._run()
state2 = wait_worker(dlg)
check(state2[0] == "ok", "栅格工作流后台线程完成", str(state2)[:300])
if state2[0] != "ok":
    print(dlg.log.toPlainText(), flush=True)
    raise RuntimeError("栅格工作流运行失败：" + str(state2)[:500])
verify_outputs(dlg, "raster", 2)
ras_res = dlg.last_result
ras_outdir = dlg.last_paths.get("outdir", OUT_RAS)

# --------------------------------------------------------------------------
# 6. 收尾
# --------------------------------------------------------------------------
section("6. 卸载插件并汇总")

plugin.unload()
check(plugin.dialog is None and len(iface.menu) == 0, "unload() 清理菜单/对话框")
app.exitQgis()

summary = {
    "qgis": Qgis.QGIS_VERSION,
    "python": sys.version.split()[0],
    "prefix": prefix,
    "scipy": stats.has_scipy(),
    "excel_engine": report.excel_engine(),
    "vector": {
        "n": N, "top_factor": vec_top.name, "top_q": float(vec_top.q),
        "outdir": vec_outdir,
        "factors": [{"name": f.name, "q": float(f.q), "p": float(f.p_value)}
                    for f in vec_res.factors],
    },
    "raster": {
        "n": int(rds.n), "warnings": rds.warnings, "outdir": ras_outdir,
        "factors": [{"name": f.name, "q": float(f.q), "p": float(f.p_value)}
                    for f in ras_res.factors],
    },
    "messages": MESSAGES,
    "checks": CHECKS,
    "passed": sum(1 for c in CHECKS if c["ok"]),
    "failed": [c for c in CHECKS if not c["ok"]],
}
with open(os.path.join(OUT, "smoke_result.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=2)

print("\n" + "=" * 72, flush=True)
print(f"试跑完成：{summary['passed']}/{len(CHECKS)} 项通过", flush=True)
print(f"输出目录：{OUT}", flush=True)
if summary["failed"]:
    print("失败项：", json.dumps(summary["failed"], ensure_ascii=False, indent=2), flush=True)
print("=" * 72, flush=True)
sys.exit(1 if summary["failed"] else 0)
