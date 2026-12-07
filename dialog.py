# -*- coding: utf-8 -*-
"""一站式地理探测器对话框：数据 → 离散化 → 统计 → 输出 → 结果预览。

UI 全部用代码构建，无需 .ui 文件与 pyuic 编译，复制目录即可安装运行。
"""
from __future__ import annotations

import os
import traceback
from contextlib import suppress
from datetime import datetime

import numpy as np
from qgis.PyQt.QtCore import Qt, QUrl
from qgis.PyQt.QtGui import QDesktopServices, QPixmap
from qgis.PyQt.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox,
    QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QRadioButton, QScrollArea,
    QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)
from qgis.core import QgsProject, QgsRasterLayer, QgsSettings, QgsVectorLayer
from qgis.gui import QgsFieldComboBox, QgsMapLayerComboBox
try:  # QGIS >= 3.44：两个 ProxyModel 由 qgis.gui 移入 qgis.core
    from qgis.core import QgsFieldProxyModel, QgsMapLayerProxyModel
except ImportError:  # QGIS <= 3.40：仍位于 qgis.gui
    try:
        from qgis.gui import QgsFieldProxyModel, QgsMapLayerProxyModel
    except ImportError:  # 极简环境：降级为不过滤，功能仍可用
        QgsFieldProxyModel = QgsMapLayerProxyModel = None

from . import __version__
from .core import data_io, detector, discretize, report, stats
from .workers import DetectorWorker

SETTINGS_PREFIX = "GeoDetectorOneStop/"


def _centered(widget: QWidget) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addStretch()
    lay.addWidget(widget)
    lay.addStretch()
    return w


class GeoDetectorDialog(QDialog):
    """主界面：五个步骤集中在一个窗口，一键运行。"""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.settings = QgsSettings()
        self.dataset = None
        self.worker = None
        self.last_result = None
        self.last_paths: dict = {}
        self._raster_rows = []

        self.setWindowTitle(f"地理探测器 · 一站式工作流  v{__version__}")
        self.setMinimumSize(940, 700)
        self.resize(1020, 780)
        self._build_ui()
        self._restore_settings()
        self._refresh_vector_fields()
        self._refresh_raster_table()
        self._refresh_y_bands()
        self._update_dependency_label()
        self._log("就绪：① 选择数据并读取 → ② 设置离散化 → ③ 统计选项 → ④ 一键运行")

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 8)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self.tabs.addTab(self._tab_data(), "① 数据")
        self.tabs.addTab(self._tab_discretization(), "② 自动离散化")
        self.tabs.addTab(self._tab_statistics(), "③ 统计选项")
        self.tabs.addTab(self._tab_output(), "④ 输出与运行")
        self.tabs.addTab(self._tab_preview(), "⑤ 结果预览")

        # 底部：进度 + 按钮
        bottom = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedWidth(260)
        self.status_label = QLabel("等待运行")
        self.status_label.setMinimumWidth(220)
        bottom.addWidget(self.progress)
        bottom.addWidget(self.status_label, 1)

        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel)
        self.btn_open = QPushButton("打开结果目录")
        self.btn_open.setEnabled(False)
        self.btn_open.clicked.connect(self._open_outdir)
        self.btn_run = QPushButton("一键运行全流程")
        self.btn_run.setObjectName("runButton")
        self.btn_run.setStyleSheet(
            "QPushButton#runButton{background:#2B6CB0;color:white;font-weight:bold;"
            "padding:7px 16px;border-radius:4px;}"
            "QPushButton#runButton:hover{background:#1A4E8A;}"
            "QPushButton#runButton:disabled{background:#A0AEC0;}")
        self.btn_run.clicked.connect(self._run)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.close)
        bottom.addWidget(self.btn_cancel)
        bottom.addWidget(self.btn_open)
        bottom.addWidget(self.btn_run)
        bottom.addWidget(btn_close)
        root.addLayout(bottom)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(112)
        self.log.setStyleSheet("QPlainTextEdit{background:#F7FAFC;font-family:Consolas,monospace;font-size:11px;}")
        root.addWidget(self.log)

    # ---- ① 数据 -------------------------------------------------------
    def _tab_data(self):
        page = QWidget()
        lay = QVBoxLayout(page)

        top = QHBoxLayout()
        self.rb_vector = QRadioButton("矢量图层（点/面属性表）")
        self.rb_raster = QRadioButton("栅格图层（波段像元值）")
        self.rb_vector.setChecked(True)
        group = QButtonGroup(page)
        group.addButton(self.rb_vector)
        group.addButton(self.rb_raster)
        self.rb_vector.toggled.connect(self._on_source_changed)
        top.addWidget(self.rb_vector)
        top.addWidget(self.rb_raster)
        top.addStretch()
        lay.addLayout(top)

        hint = QLabel(
            "提示：地理探测器要求自变量为「类型量」。本插件会自动把连续变量离散化，"
            "无需手工重分类；Y 必须为连续数值。",
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#4A5568;background:#EBF4FF;padding:6px;border-radius:4px;")
        lay.addWidget(hint)

        # 矢量
        self.vec_group = QGroupBox("矢量数据源")
        f = QFormLayout(self.vec_group)
        self.vec_layer_combo = QgsMapLayerComboBox()
        # ProxyModel enums moved between qgis.gui and qgis.core in QGIS 3.44;
        # the combo remains fully usable without a filter.
        with suppress(Exception):
            self.vec_layer_combo.setFilters(QgsMapLayerProxyModel.Filter.VectorLayer)
        self.vec_layer_combo.currentIndexChanged.connect(self._refresh_vector_fields)
        f.addRow("输入图层：", self.vec_layer_combo)

        self.y_field_combo = QgsFieldComboBox()
        # See the compatibility note above: skip filtering on older builds.
        with suppress(Exception):
            self.y_field_combo.setFilters(QgsFieldProxyModel.Filter.Numeric)
        f.addRow("因变量 Y（连续）：", self.y_field_combo)

        self.x_list = QListWidget()
        self.x_list.setMaximumHeight(150)
        self.x_list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        f.addRow("自变量 X（勾选多个）：", self.x_list)
        sel_row = QHBoxLayout()
        b_all = QPushButton("全选")
        b_none = QPushButton("清空")
        b_all.clicked.connect(lambda: self._set_all_x(True))
        b_none.clicked.connect(lambda: self._set_all_x(False))
        sel_row.addWidget(b_all)
        sel_row.addWidget(b_none)
        sel_row.addStretch()
        f.addRow("", sel_row)
        self.chk_selected = QCheckBox("仅使用当前选中的要素")
        f.addRow("", self.chk_selected)
        lay.addWidget(self.vec_group)

        # 栅格
        self.ras_group = QGroupBox("栅格数据源")
        rf = QFormLayout(self.ras_group)
        ry = QHBoxLayout()
        self.ras_y_layer = QgsMapLayerComboBox()
        # See the compatibility note above: skip filtering on older builds.
        with suppress(Exception):
            self.ras_y_layer.setFilters(QgsMapLayerProxyModel.Filter.RasterLayer)
        self.ras_y_layer.currentIndexChanged.connect(self._refresh_y_bands)
        self.ras_y_band = QComboBox()
        ry.addWidget(self.ras_y_layer, 3)
        ry.addWidget(QLabel("Y 波段"))
        ry.addWidget(self.ras_y_band, 1)
        rf.addRow("因变量 Y 图层：", ry)

        self.raster_table = QTableWidget(0, 4)
        self.raster_table.setHorizontalHeaderLabels(["使用", "变量名", "图层", "波段"])
        self.raster_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.raster_table.setMaximumHeight(210)
        rf.addRow("自变量 X 波段（勾选）：", self.raster_table)
        rbtn = QHBoxLayout()
        b_refresh = QPushButton("刷新图层列表")
        b_refresh.clicked.connect(self._refresh_raster_table)
        b_rall = QPushButton("全选")
        b_rall.clicked.connect(lambda: self._set_all_raster(True))
        b_rnone = QPushButton("清空")
        b_rnone.clicked.connect(lambda: self._set_all_raster(False))
        rbtn.addWidget(b_refresh)
        rbtn.addWidget(b_rall)
        rbtn.addWidget(b_rnone)
        rbtn.addStretch()
        rf.addRow("", rbtn)
        self.spin_max_cells = QSpinBox()
        self.spin_max_cells.setRange(1000, 2000000)
        self.spin_max_cells.setSingleStep(50000)
        self.spin_max_cells.setValue(200000)
        rf.addRow("最大参与像元数：", self.spin_max_cells)
        rhint = QLabel("不同分辨率/范围的栅格会自动重采样到 Y 图层的公共网格；超出上限时自动抽样。")
        rhint.setWordWrap(True)
        rhint.setStyleSheet("color:#718096;")
        rf.addRow("", rhint)
        lay.addWidget(self.ras_group)

        load_row = QHBoxLayout()
        self.btn_load = QPushButton("读取数据并预览")
        self.btn_load.clicked.connect(self._load_dataset)
        load_row.addWidget(self.btn_load)
        self.data_summary_label = QLabel("尚未读取数据")
        self.data_summary_label.setWordWrap(True)
        load_row.addWidget(self.data_summary_label, 1)
        lay.addLayout(load_row)
        lay.addStretch()
        self._on_source_changed()
        return page

    # ---- ② 离散化 -----------------------------------------------------
    def _tab_discretization(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        box = QGroupBox("全局方案（可一键应用到所有因子，也可在下表逐因子单独设置）")
        gl = QHBoxLayout(box)
        gl.addWidget(QLabel("离散化方法："))
        self.global_method = QComboBox()
        for key in discretize.METHOD_KEYS:
            self.global_method.addItem(discretize.METHOD_LABELS[key], key)
        gl.addWidget(self.global_method, 2)
        gl.addWidget(QLabel("分类数："))
        self.global_k = QSpinBox()
        self.global_k.setRange(2, 20)
        self.global_k.setValue(5)
        gl.addWidget(self.global_k)
        b_apply = QPushButton("应用到全部因子")
        b_apply.clicked.connect(self._apply_global_plan)
        gl.addWidget(b_apply)
        lay.addWidget(box)

        row = QHBoxLayout()
        self.btn_optimize = QPushButton("一键优选（按 q 值最大化自动挑选方法与分类数）")
        self.btn_optimize.setStyleSheet("color:#2B6CB0;font-weight:bold;")
        self.btn_optimize.clicked.connect(self._auto_optimize)
        row.addWidget(self.btn_optimize)
        row.addStretch()
        lay.addLayout(row)
        note = QLabel(
            "优选会在候选方法 × 分类数(3~8) 网格上比较因子探测 q 值并对层数做轻微惩罚；"
            "注意：过度追求 q 值可能带来过拟合，建议结合专业知识复核。",
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#718096;")
        lay.addWidget(note)

        self.disc_table = QTableWidget(0, 5)
        self.disc_table.setHorizontalHeaderLabels(
            ["因子", "方法", "分类数", "自定义断点（逗号分隔，仅 manual 生效）", "自动识别 / 优选结果"])
        self.disc_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.disc_table.setAlternatingRowColors(True)
        lay.addWidget(self.disc_table, 1)
        return page

    # ---- ③ 统计选项 ---------------------------------------------------
    def _tab_statistics(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        box = QGroupBox("统计检验设置")
        f = QFormLayout(box)
        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(0.001, 0.20)
        self.spin_alpha.setDecimals(3)
        self.spin_alpha.setSingleStep(0.01)
        self.spin_alpha.setValue(0.05)
        f.addRow("显著性水平 α：", self.spin_alpha)
        self.chk_risk = QCheckBox("风险探测：分层均值差异的 Welch t 检验")
        self.chk_eco = QCheckBox("生态探测：两因子层内方差差异的 F 检验")
        self.chk_inter = QCheckBox("交互探测：叠加分层 q(X1∩X2) 与五类判型")
        for c in (self.chk_risk, self.chk_eco, self.chk_inter):
            c.setChecked(True)
            f.addRow("", c)
        lay.addWidget(box)

        info = QGroupBox("内置统计方法与公式（插件内直接计算，无需外部软件）")
        il = QVBoxLayout(info)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText(
            "分异及因子探测\n"
            "  q = 1 - SSW/SST = 1 - Σ(N_h·σ_h²)/(N·σ²)\n"
            "  F = (N-L)/(L-1) · q/(1-q) ~ F(L-1, N-L)，p 值取右尾\n\n"
            "风险探测（t 检验）\n"
            "  t = (Ȳ_a - Ȳ_b) / sqrt(Var_a/N_a + Var_b/N_b)\n"
            "  df = (Var_a/N_a + Var_b/N_b)² / [ (Var_a/N_a)²/(N_a-1) + (Var_b/N_b)²/(N_b-1) ]\n"
            "  双侧 p 值，p < α 认为两分层 Y 均值存在显著差异\n\n"
            "生态探测（F 检验）\n"
            "  F = N1(N2-1)·SSW1 / [ N2(N1-1)·SSW2 ]，df = (N1-1, N2-1)，双侧检验\n"
            "  H0: 两因子层内方差之和相等；F > 1 表示行因子解释力更弱\n\n"
            "交互探测\n"
            "  叠加 X1、X2 形成新分层，计算 q(X1∩X2)，按王劲峰(2017) 判为：\n"
            "  非线性减弱 / 单因子非线性减弱 / 双因子增强 / 独立 / 非线性增强\n\n"
            "参考文献\n"
            "  Wang J.F. et al. (2010) IJGIS 24(1):107-127\n"
            "  王劲峰, 徐成东 (2017) 地理探测器:原理与展望, 地理学报 72(1):116-134")
        text.setStyleSheet("font-family:Consolas,monospace;font-size:11px;background:#F7FAFC;")
        il.addWidget(text)
        lay.addWidget(info, 1)
        return page

    # ---- ④ 输出 -------------------------------------------------------
    def _tab_output(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        box = QGroupBox("输出设置")
        f = QFormLayout(box)
        out_row = QHBoxLayout()
        self.out_dir = QLineEdit()
        b_browse = QPushButton("浏览…")
        b_browse.clicked.connect(self._browse_outdir)
        out_row.addWidget(self.out_dir, 1)
        out_row.addWidget(b_browse)
        f.addRow("结果目录：", out_row)
        self.chk_timestamp = QCheckBox("每次运行使用独立的时间戳子目录（避免覆盖）")
        self.chk_timestamp.setChecked(True)
        f.addRow("", self.chk_timestamp)
        lay.addWidget(box)

        dep = QGroupBox("运行环境自检")
        dl = QVBoxLayout(dep)
        self.dep_label = QLabel("")
        self.dep_label.setWordWrap(True)
        dl.addWidget(self.dep_label)
        dl.addWidget(QLabel(
            "将自动生成：q 值柱状图、交互热力图、生态/风险显著性热力图、离散化诊断图，"
            "以及 13+ 工作表的 Excel 报告、多页 PDF 报告和 JSON 结果。"))
        lay.addWidget(dep)

        self.result_files = QPlainTextEdit()
        self.result_files.setReadOnly(True)
        self.result_files.setPlaceholderText("运行完成后，此处列出全部输出文件…")
        lay.addWidget(QLabel("输出文件清单"))
        lay.addWidget(self.result_files, 1)
        lay.addStretch()
        return page

    # ---- ⑤ 结果预览 ---------------------------------------------------
    def _tab_preview(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        self.preview_hint = QLabel("尚未运行。完成一次分析后，这里会直接显示 q 值柱状图与交互热力图。")
        self.preview_hint.setWordWrap(True)
        lay.addWidget(self.preview_hint)
        self.factor_preview = QTableWidget(0, 7)
        self.factor_preview.setHorizontalHeaderLabels(
            ["排名", "因子", "q 值", "p 值", "F 值", "分层数", "显著性"])
        self.factor_preview.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.factor_preview.setMaximumHeight(190)
        lay.addWidget(self.factor_preview)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        holder = QWidget()
        hl = QVBoxLayout(holder)
        self.preview_img_q = QLabel("q 值柱状图")
        self.preview_img_q.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_img_i = QLabel("交互热力图")
        self.preview_img_i.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hl.addWidget(self.preview_img_q)
        hl.addWidget(self.preview_img_i)
        hl.addStretch()
        scroll.setWidget(holder)
        lay.addWidget(scroll, 1)
        return page

    # ------------------------------------------------------------------
    # 数据源与图层
    # ------------------------------------------------------------------
    def _on_source_changed(self):
        is_vec = self.rb_vector.isChecked()
        self.vec_group.setVisible(is_vec)
        self.ras_group.setVisible(not is_vec)

    def _refresh_vector_fields(self):
        self.x_list.clear()
        layer = self.vec_layer_combo.currentLayer()
        # setLayer may be unavailable in minimal QGIS builds.
        with suppress(Exception):
            self.y_field_combo.setLayer(layer)
        if not isinstance(layer, QgsVectorLayer):
            return
        for name in data_io.numeric_fields(layer):
            it = QListWidgetItem(name)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked)
            self.x_list.addItem(it)

    def _set_all_x(self, checked: bool):
        for i in range(self.x_list.count()):
            self.x_list.item(i).setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)

    def _checked_x_fields(self):
        return [self.x_list.item(i).text() for i in range(self.x_list.count())
                if self.x_list.item(i).checkState() == Qt.CheckState.Checked]

    def _raster_layers(self):
        return [lyr for lyr in QgsProject.instance().mapLayers().values()
                if isinstance(lyr, QgsRasterLayer)]

    def _refresh_y_bands(self):
        self.ras_y_band.clear()
        layer = self.ras_y_layer.currentLayer()
        if not isinstance(layer, QgsRasterLayer):
            return
        for b, desc in data_io.raster_bands(layer):
            self.ras_y_band.addItem(f"Band {b} · {desc}", b)

    def _refresh_raster_table(self):
        self.raster_table.setRowCount(0)
        self._raster_rows = []
        layers = self._raster_layers()
        for layer in layers:
            bands = data_io.raster_bands(layer)
            for idx, (b, desc) in enumerate(bands):
                row = self.raster_table.rowCount()
                self.raster_table.insertRow(row)
                chk = QCheckBox()
                chk.setChecked(idx < min(4, len(bands)))
                self.raster_table.setCellWidget(row, 0, _centered(chk))
                name = QLineEdit(f"{layer.name()}_B{b}")
                self.raster_table.setCellWidget(row, 1, name)
                self.raster_table.setItem(row, 2, QTableWidgetItem(layer.name()))
                bcombo = QComboBox()
                for bb, _ in bands:
                    bcombo.addItem(f"Band {bb}", bb)
                bcombo.setCurrentIndex(b - 1)
                self.raster_table.setCellWidget(row, 3, bcombo)
                self._raster_rows.append((chk, name, layer, bcombo))
        if not layers:
            self._log("提示：当前工程未加载栅格图层；如使用矢量数据请切换到「矢量图层」。")

    def _set_all_raster(self, checked: bool):
        for chk, _, _, _ in self._raster_rows:
            chk.setChecked(checked)

    def _checked_raster_specs(self):
        out = []
        for chk, name_edit, layer, bcombo in self._raster_rows:
            if chk.isChecked():
                band = bcombo.currentData()
                out.append((name_edit.text().strip() or f"{layer.name()}_B{band}",
                            layer, int(band if band is not None else bcombo.currentIndex() + 1)))
        return out

    # ------------------------------------------------------------------
    # 读取数据
    # ------------------------------------------------------------------
    def _load_dataset(self):
        try:
            self.progress.setValue(0)
            self.status_label.setText("正在读取数据…")
            if self.rb_vector.isChecked():
                layer = self.vec_layer_combo.currentLayer()
                if not isinstance(layer, QgsVectorLayer):
                    raise ValueError("请先在 QGIS 中加载并选择一个矢量图层")
                y_field = self.y_field_combo.currentField()
                if not y_field:
                    raise ValueError("请选择因变量 Y 字段")
                x_fields = self._checked_x_fields()
                if not x_fields:
                    raise ValueError("请至少勾选一个自变量 X 字段")
                if y_field in x_fields:
                    self._log(f"提示：Y 字段 {y_field} 也被选为 X，已自动排除")
                    x_fields = [f for f in x_fields if f != y_field]
                self.dataset = data_io.read_vector(
                    layer, y_field, x_fields,
                    selected_only=self.chk_selected.isChecked(),
                    progress=lambda d, t, m: self.progress.setValue(int(100 * d / max(1, t))),
                )
            else:
                layer = self.ras_y_layer.currentLayer()
                if not isinstance(layer, QgsRasterLayer):
                    raise ValueError("请先加载并选择一个栅格图层作为 Y")
                band = self.ras_y_band.currentData()
                if band is None:
                    raise ValueError("请选择 Y 波段")
                specs = self._checked_raster_specs()
                if not specs:
                    raise ValueError("请至少勾选一个自变量 X 栅格波段")
                self.dataset = data_io.read_raster(
                    layer, int(band), specs,
                    max_cells=int(self.spin_max_cells.value()),
                    progress=lambda d, t, m: self.progress.setValue(int(100 * d / max(1, t))),
                )
            self.progress.setValue(100)
            self.data_summary_label.setText(
                f"✓ {self.dataset.describe()}  |  Y 有效值 "
                f"{int(np.isfinite(self.dataset.y).sum())} 个")
            self._log(f"数据读取成功：{self.dataset.describe()}")
            for w in self.dataset.warnings:
                self._log(f"[提示] {w}")
            self._build_disc_table()
            self.tabs.setCurrentIndex(1)
        except Exception as exc:
            self.progress.setValue(0)
            self.status_label.setText("读取失败")
            self._log(f"[错误] {exc}")
            QMessageBox.warning(self, "读取数据失败", f"{exc}\n\n{traceback.format_exc(limit=3)}")

    # ------------------------------------------------------------------
    # 离散化表
    # ------------------------------------------------------------------
    def _build_disc_table(self):
        if self.dataset is None:
            return
        self.disc_table.setRowCount(0)
        for name in self.dataset.x:
            row = self.disc_table.rowCount()
            self.disc_table.insertRow(row)
            it = QTableWidgetItem(name)
            it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            self.disc_table.setItem(row, 0, it)
            combo = QComboBox()
            for key in discretize.METHOD_KEYS:
                combo.addItem(discretize.METHOD_LABELS[key], key)
            idx = combo.findData(self.global_method.currentData())
            combo.setCurrentIndex(max(0, idx))
            self.disc_table.setCellWidget(row, 1, combo)
            spin = QSpinBox()
            spin.setRange(2, 20)
            spin.setValue(int(self.global_k.value()))
            self.disc_table.setCellWidget(row, 2, spin)
            edit = QLineEdit()
            edit.setPlaceholderText("例如：100, 200, 350")
            self.disc_table.setCellWidget(row, 3, edit)
            hint = QTableWidgetItem("待计算")
            hint.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.disc_table.setItem(row, 4, hint)

    def _apply_global_plan(self):
        method = self.global_method.currentData()
        k = int(self.global_k.value())
        for row in range(self.disc_table.rowCount()):
            c = self.disc_table.cellWidget(row, 1)
            s = self.disc_table.cellWidget(row, 2)
            if c:
                c.setCurrentIndex(max(0, c.findData(method)))
            if s:
                s.setValue(k)
            self.disc_table.item(row, 4).setText("已应用全局方案")
        self._log(f"已把全局方案（{discretize.METHOD_LABELS.get(method)} / {k} 类）应用到所有因子")

    def _auto_optimize(self):
        if self.dataset is None:
            QMessageBox.information(self, "提示", "请先在「① 数据」页点击「读取数据并预览」。")
            return
        try:
            y = np.asarray(self.dataset.y, dtype=float).ravel()
            n = y.size
            if n > 3000:
                idx = np.linspace(0, n - 1, 3000).astype(int)
                y_s, xs_s = y[idx], {k: np.asarray(v, dtype=float).ravel()[idx]
                                     for k, v in self.dataset.x.items()}
                self._log("优选使用 3000 个等距样本以加速计算")
            else:
                y_s, xs_s = y, {k: np.asarray(v, dtype=float).ravel()
                                for k, v in self.dataset.x.items()}
            candidates = ["quantile", "equal_interval", "geometric_interval", "kmeans"]
            rows = {self.disc_table.item(r, 0).text(): r
                    for r in range(self.disc_table.rowCount())}
            total = len(xs_s) * (len(candidates) * 6 + 1)
            done = 0
            self.btn_optimize.setEnabled(False)
            for name, vals in xs_s.items():
                best = None  # (score, q, method, k)
                for method in candidates:
                    for k in range(3, 9):
                        d = discretize.discretize(vals, name, method, k)
                        fs = detector.factor_detector(y_s, d.labels, name, 0.05)
                        if fs is None:
                            continue
                        score = fs.q - 0.002 * (fs.n_strata - 2)
                        if best is None or score > best[0]:
                            best = (score, fs.q, method, k)
                        done += 1
                        self.progress.setValue(int(100 * done / max(1, total)))
                        QApplication.processEvents()
                if best is not None:
                    d2 = discretize.discretize(vals, name, "natural_breaks", best[3])
                    fs2 = detector.factor_detector(y_s, d2.labels, name, 0.05)
                    if fs2 and fs2.q - 0.002 * (fs2.n_strata - 2) > best[0]:
                        best = (fs2.q - 0.002 * (fs2.n_strata - 2), fs2.q,
                                "natural_breaks", best[3])
                done += 1
                self.progress.setValue(int(100 * done / max(1, total)))
                QApplication.processEvents()
                r = rows.get(name)
                if r is None or best is None:
                    continue
                c, s = self.disc_table.cellWidget(r, 1), self.disc_table.cellWidget(r, 2)
                c.setCurrentIndex(max(0, c.findData(best[2])))
                s.setValue(best[3])
                self.disc_table.item(r, 4).setText(
                    f"✓ {discretize.METHOD_LABELS.get(best[2])}, {best[3]} 类, q={best[1]:.4f}")
                self._log(f"优选 {name}: {discretize.METHOD_LABELS.get(best[2])} / "
                          f"{best[3]} 类 / q={best[1]:.4f}")
            self.progress.setValue(100)
            self.status_label.setText("优选完成")
        except Exception as exc:
            self._log(f"[错误] 优选失败：{exc}")
            QMessageBox.warning(self, "优选失败", str(exc))
        finally:
            self.btn_optimize.setEnabled(True)

    def _collect_plans(self):
        plans = {}
        for row in range(self.disc_table.rowCount()):
            name = self.disc_table.item(row, 0).text()
            c = self.disc_table.cellWidget(row, 1)
            s = self.disc_table.cellWidget(row, 2)
            e = self.disc_table.cellWidget(row, 3)
            plans[name] = detector.DiscretizationPlan(
                method=c.currentData() if c else "auto",
                n_classes=int(s.value()) if s else 5,
                manual_breaks=(e.text().strip() or None) if e else None,
            )
        return plans

    # ------------------------------------------------------------------
    # 输出 / 运行
    # ------------------------------------------------------------------
    def _default_outdir(self):
        home = os.path.expanduser("~")
        return os.path.join(home, "GeoDetector_Output")

    def _browse_outdir(self):
        d = QFileDialog.getExistingDirectory(self, "选择结果输出目录",
                                             self.out_dir.text() or self._default_outdir())
        if d:
            self.out_dir.setText(d)

    def _update_dependency_label(self):
        try:
            import matplotlib
            mpl = matplotlib.__version__
        except Exception:
            mpl = "未安装（图表功能不可用）"
        engine = report.excel_engine() or "无 → 自动导出 CSV 表包"
        scipy = "已启用（快速）" if stats.has_scipy() else "未安装 → 已启用内置 Beta 函数兜底"
        self.dep_label.setText(
            f"numpy ✓  |  matplotlib {mpl}  |  scipy {scipy}  |  Excel 引擎：{engine}\n"
            "最低依赖：numpy（QGIS 自带）；其余依赖均有自动降级方案，无需手动安装。")

    def _run(self):
        try:
            if self.dataset is None:
                self._load_dataset()
                if self.dataset is None:
                    return
            if self.disc_table.rowCount() == 0:
                self._build_disc_table()
            if self.disc_table.rowCount() == 0:
                raise ValueError("没有可用的自变量，请返回「① 数据」页重新读取")
            if not (self.chk_risk.isChecked() or self.chk_eco.isChecked()
                    or self.chk_inter.isChecked()):
                raise ValueError("请至少启用一种探测（因子探测始终执行）")
            base = self.out_dir.text().strip() or self._default_outdir()
            outdir = (os.path.join(base, datetime.now().strftime("GeoDetector_%Y%m%d_%H%M%S"))
                      if self.chk_timestamp.isChecked() else base)
            os.makedirs(outdir, exist_ok=True)
            if not os.access(outdir, os.W_OK):
                raise ValueError(f"输出目录不可写：{outdir}")

            plans = self._collect_plans()
            options = {
                "y_name": self.dataset.y_name,
                "alpha": float(self.spin_alpha.value()),
                "do_risk": self.chk_risk.isChecked(),
                "do_ecological": self.chk_eco.isChecked(),
                "do_interaction": self.chk_inter.isChecked(),
            }
            self._set_busy(True)
            self._log(f"开始运行 → {outdir}")
            self.worker = DetectorWorker(self.dataset, plans, options, outdir, self)
            self.worker.progressed.connect(self._on_progress)
            self.worker.succeeded.connect(self._on_success)
            self.worker.failed.connect(self._on_failed)
            self.worker.cancelled.connect(self._on_cancelled)
            self.worker.start()
        except Exception as exc:
            self._set_busy(False)
            self._log(f"[错误] {exc}")
            QMessageBox.warning(self, "无法运行", str(exc))

    def _cancel(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.status_label.setText("正在取消…")

    def _set_busy(self, busy: bool):
        self.btn_run.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)
        self.btn_load.setEnabled(not busy)
        self.btn_optimize.setEnabled(not busy)
        self.btn_open.setEnabled(not busy and bool(self.last_paths))

    def _on_progress(self, pct, msg):
        self.progress.setValue(int(pct))
        self.status_label.setText(msg)
        self._log(f"[{int(pct):3d}%] {msg}")

    def _on_success(self, result, paths):
        self._set_busy(False)
        self.last_result, self.last_paths = result, paths
        self.status_label.setText("✓ 全部完成")
        self._log("=" * 60)
        self._log("结果摘要（按 q 值排序）：")
        for f in sorted(result.factors, key=lambda z: z.rank):
            self._log(f"  #{f.rank} {f.name}: q={f.q:.4f}, p={f.p_value:.4g}, "
                      f"F={f.f_value:.2f}, L={f.n_strata}, "
                      f"{'显著' if f.significant else '不显著'}")
        for w in result.warnings:
            self._log(f"  [提示] {w}")
        self._log(f"输出目录：{paths['outdir']}")
        files = [paths.get("excel", ""), paths.get("pdf", ""), paths.get("json", "")]
        files += list(paths.get("pngs", []))
        self.result_files.setPlainText("\n".join(p for p in files if p))
        self._update_preview(result, paths)
        self.tabs.setCurrentIndex(4)
        QMessageBox.information(
            self, "分析完成",
            f"已完成全部四大探测并生成可视化成果。\n\n"
            f"Excel：{paths.get('excel', '')}\n"
            f"PDF：{paths.get('pdf', '')}\n"
            f"目录：{paths['outdir']}\n\n"
            f"共 {len(paths.get('pngs', []))} 张图表，"
            f"主导因子：{sorted(result.factors, key=lambda z: z.rank)[0].name}")

    def _on_failed(self, msg, tb):
        self._set_busy(False)
        self.progress.setValue(0)
        self.status_label.setText("运行失败")
        self._log(f"[错误] {msg}")
        self._log(tb)
        QMessageBox.critical(self, "运行失败", f"{msg}\n\n详细堆栈已写入运行日志。")

    def _on_cancelled(self):
        self._set_busy(False)
        self.progress.setValue(0)
        self.status_label.setText("已取消")
        self._log("用户取消了本次计算")

    def _update_preview(self, result, paths):
        rows = sorted(result.factors, key=lambda z: z.rank)
        self.factor_preview.setRowCount(len(rows))
        for i, f in enumerate(rows):
            vals = [str(f.rank), f.name, f"{f.q:.4f}", f"{f.p_value:.4g}",
                    f"{f.f_value:.2f}", str(f.n_strata), "是" if f.significant else "否"]
            for c, v in enumerate(vals):
                self.factor_preview.setItem(i, c, QTableWidgetItem(v))
        inter_txt = ""
        if result.interaction:
            pairs = [d for d in result.interaction.details if d["因子1"] != d["因子2"]]
            top = sorted(pairs, key=lambda d: d["q(交互)"], reverse=True)[:3]
            inter_txt = "  |  ".join(
                f"{d['因子1']}∩{d['因子2']}: q={d['q(交互)']:.3f} ({d['交互类型']})"
                for d in top)
        self.preview_hint.setText(
            f"✓ 完成：N={result.n}，α={result.alpha}，{len(result.factors)} 个因子。"
            + (f"  最强交互：{inter_txt}" if inter_txt else ""))
        for label, key in ((self.preview_img_q, "q_png"),
                           (self.preview_img_i, "interaction_png")):
            p = paths.get(key, "")
            if p and os.path.exists(p):
                pm = QPixmap(p)
                if not pm.isNull():
                    label.setPixmap(pm.scaledToWidth(900, Qt.TransformationMode.SmoothTransformation))
                    label.setText("")
                else:
                    label.setText("图片加载失败")
            else:
                label.setText("暂无图片")

    def _open_outdir(self):
        d = self.last_paths.get("outdir") or self.out_dir.text().strip()
        if d and os.path.isdir(d):
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))
        else:
            QMessageBox.information(self, "提示", "结果目录尚不存在，请先运行一次分析。")

    # ------------------------------------------------------------------
    # 设置与日志
    # ------------------------------------------------------------------
    def _log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log.appendPlainText(f"[{ts}] {msg}")
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def _restore_settings(self):
        s = self.settings
        self.out_dir.setText(s.value(SETTINGS_PREFIX + "outdir", self._default_outdir()))
        self.spin_alpha.setValue(float(s.value(SETTINGS_PREFIX + "alpha", 0.05)))
        self.global_k.setValue(int(s.value(SETTINGS_PREFIX + "k", 5)))
        idx = self.global_method.findData(s.value(SETTINGS_PREFIX + "method", "auto"))
        self.global_method.setCurrentIndex(max(0, idx))
        self.chk_timestamp.setChecked(
            s.value(SETTINGS_PREFIX + "timestamp", True, type=bool))
        self.chk_risk.setChecked(s.value(SETTINGS_PREFIX + "risk", True, type=bool))
        self.chk_eco.setChecked(s.value(SETTINGS_PREFIX + "eco", True, type=bool))
        self.chk_inter.setChecked(s.value(SETTINGS_PREFIX + "inter", True, type=bool))
        if s.value(SETTINGS_PREFIX + "raster", False, type=bool):
            self.rb_raster.setChecked(True)
            self._on_source_changed()

    def _save_settings(self):
        s = self.settings
        s.setValue(SETTINGS_PREFIX + "outdir", self.out_dir.text())
        s.setValue(SETTINGS_PREFIX + "alpha", float(self.spin_alpha.value()))
        s.setValue(SETTINGS_PREFIX + "k", int(self.global_k.value()))
        s.setValue(SETTINGS_PREFIX + "method", self.global_method.currentData())
        s.setValue(SETTINGS_PREFIX + "timestamp", self.chk_timestamp.isChecked())
        s.setValue(SETTINGS_PREFIX + "risk", self.chk_risk.isChecked())
        s.setValue(SETTINGS_PREFIX + "eco", self.chk_eco.isChecked())
        s.setValue(SETTINGS_PREFIX + "inter", self.chk_inter.isChecked())
        s.setValue(SETTINGS_PREFIX + "raster", self.rb_raster.isChecked())

    def closeEvent(self, event):  # noqa: N802
        self._save_settings()
        if self.worker is not None and self.worker.isRunning():
            ret = QMessageBox.question(
                self, "计算尚未结束", "后台计算仍在运行，确定要关闭吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if ret != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.worker.cancel()
            self.worker.wait(3000)
        event.accept()
