# -*- coding: utf-8 -*-
"""PyQGIS 数据读取层：把矢量属性表 / 栅格波段统一成 numpy 数组。

设计原则
--------
1. 只在主线程调用（QGIS 图层对象不是线程安全的），取完数再交给后台计算线程；
2. 栅格：优先 GDAL 直读（同网格时最快），网格不一致时用 QgsRasterDataProvider.block()
   在公共网格上重采样；自动处理 NoData 与抽样；
3. 缺失值统一用 NaN 表示，Y 缺失整行剔除，X 缺失由探测器按因子剔除。
"""
from __future__ import annotations

import math
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:
    from qgis.core import NULL, QgsRectangle
    _HAS_QGIS = True
except Exception:  # 允许在没有 QGIS 的环境里 import 本模块做静态检查
    NULL = object()
    QgsRectangle = None
    _HAS_QGIS = False


@dataclass
class Dataset:
    """一次分析所需的全部数值数据。"""
    y: np.ndarray
    x: Dict[str, np.ndarray]
    y_name: str
    source: str
    warnings: List[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return int(self.y.size)

    def describe(self) -> str:
        return (f"{self.source} | Y={self.y_name} | N={self.n} | "
                f"X={len(self.x)} 个（{', '.join(self.x)}）")


def _to_float(value) -> float:
    """QVariant / NULL / 字符串数值 → float，无法转换则为 NaN。"""
    if value is None:
        return float("nan")
    if _HAS_QGIS and value is NULL:
        return float("nan")
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        s = value.strip()
        if s == "" or s.lower() in ("null", "nan", "none", "n/a"):
            return float("nan")
        value = s
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")


# --------------------------------------------------------------------------
# 矢量
# --------------------------------------------------------------------------

def numeric_fields(layer) -> List[str]:
    """列出图层中可作为连续变量的数值型字段（排除几何/非数值）。"""
    out = []
    for fld in layer.fields():
        t = None
        # QGIS builds expose field type through slightly different APIs.
        with suppress(Exception):
            t = int(fld.type())
        if t is None:
            continue
        # QVariant 数值类型：Int=2, UInt=3, LongLong=4, ULongLong=5, Double=6
        if t in (2, 3, 4, 5, 6, 38):
            out.append(fld.name())
    if not out:
        numeric_hints = ("int", "real", "float", "double", "numeric")
        for fld in layer.fields():
            type_name = (fld.typeName() or "").lower()
            if any(hint in type_name for hint in numeric_hints):
                out.append(fld.name())
    return out


def read_vector(layer, y_field: str, x_fields: Sequence[str],
                selected_only: bool = False, progress=None) -> Dataset:
    """读取矢量图层属性表。"""
    if not _HAS_QGIS:
        raise RuntimeError("未检测到 PyQGIS 环境")
    names = [y_field] + [f for f in x_fields if f != y_field]
    buckets: Dict[str, List[float]] = {n: [] for n in names}
    feats = layer.getSelectedFeatures() if selected_only else layer.getFeatures()
    total = max(1, layer.featureCount())
    for i, feat in enumerate(feats):
        for nm in names:
            buckets[nm].append(_to_float(feat.attribute(nm)))
        if progress and i % 500 == 0:
            progress(i, total, f"读取矢量要素 {i}/{total}")
    y = np.asarray(buckets[y_field], dtype=float).ravel()
    x = {nm: np.asarray(buckets[nm], dtype=float).ravel()
         for nm in names if nm != y_field}
    warn = []
    if selected_only:
        warn.append("仅使用了当前选中的要素")
    if y.size == 0:
        raise ValueError("图层中没有可读取的要素")
    return Dataset(y=y, x=x, y_name=y_field,
                   source=f"矢量图层：{layer.name()}", warnings=warn)


# --------------------------------------------------------------------------
# 栅格
# --------------------------------------------------------------------------

def raster_bands(layer) -> List[Tuple[int, str]]:
    """返回 [(波段号, 描述)]。"""
    out = []
    for b in range(1, layer.bandCount() + 1):
        try:
            desc = layer.bandName(b) or f"Band {b}"
        except Exception:
            desc = f"Band {b}"
        out.append((b, desc))
    return out


def _nodata_mask(arr: np.ndarray, nodata) -> np.ndarray:
    mask = ~np.isfinite(arr)
    if nodata is not None:
        try:
            nd = float(nodata)
            if math.isfinite(nd):
                mask |= np.isclose(arr, nd, rtol=0, atol=1e-9)
        except (TypeError, ValueError):
            pass
    return mask


def _gdal_read(layer, band: int):
    """GDAL 直读路径，返回 (array, nodata)；不可用则返回 (None, None)。"""
    try:
        from osgeo import gdal
    except Exception:
        return None, None
    try:
        ds = gdal.Open(layer.source())
        if ds is None:
            return None, None
        rb = ds.GetRasterBand(band)
        arr = np.asarray(rb.ReadAsArray(), dtype=np.float64)
        return arr, rb.GetNoDataValue()
    except Exception:
        return None, None


def _block_to_numpy(block, rows: int, cols: int) -> np.ndarray:
    """把 QgsRasterBlock 转成 (rows, cols) 的 float64 数组（多策略兼容）。"""
    raw = None
    for getter in ("data", "buffer"):
        # Provider blocks expose their payload differently across QGIS builds.
        with suppress(Exception):
            fn = getattr(block, getter)
            b = fn()
            if b is not None:
                raw = bytes(b)
                if raw:
                    break
    if raw:
        size = rows * cols
        for dt in (np.float32, np.float64, np.int16, np.uint16, np.int32,
                   np.uint32, np.uint8, np.int8):
            if len(raw) == size * np.dtype(dt).itemsize:
                return np.frombuffer(raw, dtype=dt, count=size).reshape(rows, cols).astype(float)
        # 有些 provider 会多返回一行/一列的 padding
        for dt in (np.float32, np.float64, np.int16, np.uint16, np.int32, np.uint32, np.uint8):
            itemsize = np.dtype(dt).itemsize
            if len(raw) % itemsize == 0:
                flat = np.frombuffer(raw, dtype=dt)
                if flat.size >= size:
                    return flat[:size].reshape(rows, cols).astype(float)
    if hasattr(block, "value"):
        out = np.empty((rows, cols), dtype=np.float64)
        for r in range(rows):
            for c in range(cols):
                try:
                    out[r, c] = float(block.value(r, c))
                except Exception:
                    out[r, c] = np.nan
        return out
    raise RuntimeError("无法把栅格块转换为数组（QGIS 版本不兼容）")


def _qgis_block_read(layer, band: int, extent, cols: int, rows: int) -> np.ndarray:
    provider = layer.dataProvider()
    block = provider.block(band, extent, cols, rows)
    if block is None or not block.isValid():
        raise RuntimeError(f"栅格 {layer.name()} 波段 {band} 读取失败")
    return _block_to_numpy(block, rows, cols)


def _provider_nodata(layer, band: int):
    try:
        return layer.dataProvider().sourceNoDataValue(band)
    except Exception:
        return None


def read_raster(y_layer, y_band: int,
                x_specs: Sequence[Tuple[str, object, int]],
                max_cells: int = 200000, progress=None) -> Dataset:
    """读取 Y 栅格与多个 X 栅格波段，自动对齐到公共网格。

    x_specs: [(变量名, 图层, 波段号), ...]
    """
    if not _HAS_QGIS:
        raise RuntimeError("未检测到 PyQGIS 环境")
    if max_cells < 1000:
        max_cells = 1000

    all_specs = [("__Y__", y_layer, int(y_band))] + list(x_specs)
    gdal_cache: Dict[int, Tuple[np.ndarray, object]] = {}
    shapes = []
    for i, (_, lyr, band) in enumerate(all_specs):
        arr, nd = _gdal_read(lyr, band)
        gdal_cache[i] = (arr, nd)
        shapes.append(None if arr is None else arr.shape)

    usable = [s for s in shapes if s is not None]
    same_grid = len(usable) == len(all_specs) and len(set(usable)) == 1
    warnings: List[str] = []

    if same_grid:
        # 形状相同但仍需检查地理范围/分辨率是否一致，避免"形同而位不同"
        ext = y_layer.extent()
        for _, lyr, _ in [s for s in all_specs[1:]]:
            # Extent comparison is advisory only; some providers do not expose
            # a valid extent at this stage.
            with suppress(Exception):
                e = lyr.extent()
                if (abs(e.xMinimum() - ext.xMinimum()) > 1e-6 or
                        abs(e.yMinimum() - ext.yMinimum()) > 1e-6 or
                        abs(e.width() - ext.width()) > 1e-6):
                    warnings.append(f"图层 {lyr.name()} 与 Y 图层空间范围不同，请确认投影与分辨率一致")
        ref = gdal_cache[0][0]
        h, w = ref.shape
        step = max(1, int(math.ceil(math.sqrt((h * w) / float(max_cells)))))
        arrays = []
        for i, (_, lyr, band) in enumerate(all_specs):
            arr, nd = gdal_cache[i]
            arr = arr[::step, ::step].astype(np.float64, copy=True)
            arr[_nodata_mask(arr, nd)] = np.nan
            arrays.append(arr.ravel())
        if step > 1:
            warnings.append(f"栅格按 {step}×{step} 抽样，实际使用 {arrays[0].size} 个像元")
    else:
        # 不同网格：用 Y 的范围作为公共网格，通过 QGIS provider 重采样
        prov = y_layer.dataProvider()
        width, height = int(prov.xSize()), int(prov.ySize())
        step = max(1, int(math.ceil(math.sqrt((width * height) / float(max_cells)))))
        cols = max(1, int(math.ceil(width / step)))
        rows = max(1, int(math.ceil(height / step)))
        extent = y_layer.extent()
        arrays = []
        for j, (_, lyr, band) in enumerate(all_specs):
            arr = _qgis_block_read(lyr, band, extent, cols, rows)
            nd = _provider_nodata(lyr, band)
            arr[_nodata_mask(arr, nd)] = np.nan
            arrays.append(arr.ravel())
            if progress:
                progress(j + 1, len(all_specs), f"重采样读取栅格 {lyr.name()} 波段 {band}")
        warnings.append("检测到栅格网格不一致，已自动重采样到 Y 图层的公共网格")
        warnings.append(f"公共网格 {cols}×{rows}，共 {cols * rows} 个像元")

    y = arrays[0]
    x: Dict[str, np.ndarray] = {}
    for i, (name, lyr, band) in enumerate(x_specs, start=1):
        nm = str(name).strip() or f"{lyr.name()}_B{band}"
        base, k = nm, 2
        while nm in x:
            nm = f"{base}_{k}"
            k += 1
        x[nm] = arrays[i]

    return Dataset(y=y, x=x, y_name=f"{y_layer.name()} · Band {y_band}",
                   source=f"栅格图层：{y_layer.name()}", warnings=warnings)


def vector_layer_names(layer) -> List[str]:
    """供 UI 使用的字段名清单。"""
    return [f.name() for f in layer.fields()]
