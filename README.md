# GeoDetector One-Stop (QGIS Plugin)

一站式地理探测器（Geographical Detector）工作流插件：从数据前处理到结果可视化全流程自动化。

**English summary:** A one-stop, wizard-style plugin for the Geographical Detector (GeoDetector) method in QGIS. It reads continuous variables directly from vector attribute tables or raster bands, discretizes them automatically (Jenks natural breaks, quantile, equal interval, geometric interval, standard deviation, 1-D k-means, custom breaks), runs all four detectors in-plugin (factor differentiation & q statistic with F-test, risk detector with Welch t-test, ecological detector with F-test, interaction detector with the five interaction types), and produces q-value bar charts, interaction heatmaps, multi-sheet Excel and multi-page PDF reports.

## 功能亮点

- **前处理**：矢量字段多选 / 栅格波段多选；栅格网格不一致时自动重采样到 Y 图层公共网格，超出上限自动抽样；NULL、字符串数值、NoData 自动清洗。
- **离散化**：8 种方法（自然断点/Jenks、分位数、等间距、几何间隔、标准差、一维 K-Means、自定义断点、类别量自动识别），可逐因子设置，支持按 q 值最大化一键优选。
- **统计检验**（插件内直接计算，无需外部软件）：
  - 因子探测：`q = 1 − SSW/SST`，`F = (N−L)/(L−1)·q/(1−q)` ~ F(L−1, N−L)
  - 风险探测：分层均值 + Welch t 检验（Satterthwaite 自由度）
  - 生态探测：`F = N₁(N₂−1)·SSW₁ / [N₂(N₁−1)·SSW₂]`，df=(N₁−1, N₂−1)
  - 交互探测：叠加分层 q(X1∩X2)，五类判型（非线性减弱/单因子非线性减弱/双因子增强/独立/非线性增强）
- **成果输出**：q 值柱状图、交互热力图、生态/风险显著性热力图、离散化诊断图；14 工作表 Excel（含原生图表、色阶、内嵌图片）、多页 PDF、JSON、CSV 降级方案。
- **依赖**：最低只需 QGIS 自带 numpy；scipy / openpyxl 缺失时自动降级（内置正则化不完全 Beta 函数 / xlsxwriter / CSV），核心算法不依赖 PyQGIS，可独立单元测试。

## 安装与使用

1. QGIS 菜单 **插件 → 管理并安装插件 → 从 ZIP 安装**，选择 `geodetector_plugin.zip`（或解压到用户插件目录 `python/plugins/`）。
2. 工具栏点击「地理探测器」图标打开五步向导：① 选择数据并读取 → ② 自动离散化 → ③ 统计选项 → ④ 一键运行 → ⑤ 结果预览。
3. 结果输出到 `~/GeoDetector_Output/`（时间戳子目录防覆盖），运行完成后自动弹出摘要与文件清单。

**公式依据**：Wang J.F. et al. (2010) Geographical detector: detecting spatial stratified heterogeneity, *IJGIS* 24(1):107–127；王劲峰、徐成东 (2017) 地理探测器：原理与展望，地理学报 72(1):116–134。

## 测试

- `tests/test_core.py`：15 项核心算法单元测试（不依赖 QGIS）。
- `tests/demo_run.py`：合成数据全流程演示（Excel/PDF/PNG/JSON）。
- `tests/qgis_smoke.py`：真实 QGIS 环境集成试跑（矢量 + 栅格 + 异分辨率重采样，68 项检查）。运行方式：
  `"C:\Program Files\QGIS\bin\python-qgis-ltr.bat" tests/qgis_smoke.py`

## 许可

GPL-2.0-or-later，见 [LICENSE](LICENSE)。已在 QGIS 3.44.14（Windows，Python 3.12 / Qt 5.15）完成全流程实测；Linux/macOS 理论兼容（纯 Python + Qt/PyQt），欢迎反馈。本插件当前标记为 experimental（实验性），待更多平台用户验证后转正。

## 引用 / Contact

- Issue tracker 与源码仓库见插件主页（metadata 中的 homepage / repository / tracker）。
- 数据集要求：Y 为连续变量，X 可为连续变量（自动离散化）或类别量。
