# -*- coding: utf-8 -*-
"""GeoDetector 核心算法包（不含任何 PyQGIS 依赖，可独立测试）。"""

from .stats import has_scipy  # noqa: F401

__version__ = "1.0.0"
__all__ = ["stats", "discretize", "detector", "charts", "report"]
