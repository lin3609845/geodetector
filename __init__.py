# -*- coding: utf-8 -*-
"""QGIS 插件入口：classFactory 必须返回插件类实例。"""
from __future__ import annotations


def classFactory(iface):  # noqa: N802 - QGIS 约定命名
    from .plugin import GeoDetectorPlugin
    return GeoDetectorPlugin(iface)


__version__ = "1.0.0"
