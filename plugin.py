# -*- coding: utf-8 -*-
"""QGIS 插件主控类：注册菜单、工具栏、对话框生命周期。"""
from __future__ import annotations

import os
from contextlib import suppress

from qgis.PyQt.QtCore import QObject
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))


class GeoDetectorPlugin(QObject):
    """一站式地理探测器插件。"""

    MENU_NAME = "地理探测器(&G)"

    def __init__(self, iface):
        super().__init__()
        self.iface = iface
        self.action = None
        self.dialog = None

    def initGui(self):  # noqa: N802 - QGIS 约定命名
        icon_path = os.path.join(PLUGIN_DIR, "icons", "icon.svg")
        icon = QIcon(icon_path) if os.path.exists(icon_path) else QIcon()
        self.action = QAction(icon, "地理探测器 · 一站式工作流", self.iface.mainWindow())
        self.action.setObjectName("geoDetectorOneStopAction")
        self.action.setToolTip("读取矢量/栅格 → 自动离散化 → 四大探测 → 图表与 Excel/PDF 报告")
        self.action.setStatusTip("打开地理探测器一站式工作流")
        self.action.triggered.connect(self.run)
        self.iface.addPluginToMenu(self.MENU_NAME, self.action)
        self.iface.addToolBarIcon(self.action)

    def unload(self):  # noqa: N802 - QGIS 约定命名
        if self.action is not None:
            self.iface.removePluginMenu(self.MENU_NAME, self.action)
            self.iface.removeToolBarIcon(self.action)
            self.action.deleteLater()
            self.action = None
        if self.dialog is not None:
            # The widget may already have been destroyed by Qt.
            with suppress(Exception):
                self.dialog.close()
                self.dialog.deleteLater()
            self.dialog = None

    def run(self):
        if self.dialog is None:
            from .dialog import GeoDetectorDialog
            self.dialog = GeoDetectorDialog(self.iface, self.iface.mainWindow())
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()
