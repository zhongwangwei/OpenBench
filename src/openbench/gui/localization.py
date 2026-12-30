"""Small runtime English/Chinese translator for the Qt GUI."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QGroupBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QTabWidget,
    QTableWidget,
    QTreeWidget,
    QWidget,
)

from openbench.config.user_settings import load_user_settings, save_user_settings

logger = logging.getLogger(__name__)

LANGUAGE_KEY = "gui_language"
ENGLISH = "en"
CHINESE = "zh_CN"


ZH_CN = {
    "OpenBench NML Wizard": "OpenBench NML 配置向导",
    "About": "关于",
    "About OpenBench": "关于 OpenBench",
    "Open Source Land Surface Model Benchmarking System": "开源陆面模式评估系统",
    "Copyright: CoLM LSM Development Team, School of Atmospheric Sciences, SYSU": (
        "版权所有：CoLM陆面模式开发团队，中山大学大气科学学院"
    ),
    "Developed and maintained by\nCoLM LSM Development Team\nSchool of Atmospheric Sciences, SYSU\n\nContact\nZhongwang Wei (魏忠旺)\nweizhw6@mail.sysu.edu.cn": (
        "开发与维护\nCoLM陆面模式开发团队\n中山大学大气科学学院\n\n联系人\n魏忠旺\nweizhw6@mail.sysu.edu.cn"
    ),
    "Percent Bias (PBIAS)": "百分比偏差（PBIAS）",
    "Absolute Percent Bias (APB)": "绝对百分比偏差（APB）",
    "Root Mean Squared Error (RMSE)": "均方根误差（RMSE）",
    "Unbiased Root Mean Squared Error (ubRMSE)": "无偏均方根误差（ubRMSE）",
    "Centered Root Mean Square Difference (CRMSD)": "中心化均方根差（CRMSD）",
    "Mean Absolute Error (MAE)": "平均绝对误差（MAE）",
    "Bias (BIAS)": "偏差（BIAS）",
    "Likelihood (L)": "似然指标（L）",
    "Correlation Coefficient (r)": "相关系数（r）",
    "Coefficient of Determination (R²)": "决定系数（R²）",
    "Nash–Sutcliffe Efficiency (NSE)": "纳什–萨特克利夫效率系数（NSE）",
    "Kling–Gupta Efficiency (KGE)": "克林–古普塔效率系数（KGE）",
    "Kling–Gupta Efficiency Skill Score (KGESS)": "克林–古普塔效率技巧评分（KGESS）",
    "Relative Variability (RV)": "相对变异性（RV）",
    "Unbiased Nash–Sutcliffe Efficiency (ubNSE)": "无偏纳什–萨特克利夫效率系数（ubNSE）",
    "Unbiased Correlation Coefficient (ubr)": "无偏相关系数（ubr）",
    "Unbiased Coefficient of Determination (ubR²)": "无偏决定系数（ubR²）",
    "Relative Maximum Deviation (PCmax)": "相对最大值偏差（PCmax）",
    "Relative Minimum Deviation (PCmin)": "相对最小值偏差（PCmin）",
    "Relative Amplitude Deviation (PCamp)": "相对振幅偏差（PCamp）",
    "Annual Peak Flow Bias (APFB)": "年峰值流量偏差（APFB）",
    "Slope-adjusted Coefficient of Determination (br²)": "斜率修正决定系数（br²）",
    "Coefficient of Persistence (CP)": "持续性系数（CP）",
    "Refined Index of Agreement (dr)": "改进一致性指数（dr）",
    "Model Fidelity Metric Phase Component (MFM-ω)": "模式保真度指标相位分量（MFM-ω）",
    "Model Fidelity Metric Variability Component (MFM-φ)": "模式保真度指标变异分量（MFM-φ）",
    "Model Fidelity Metric Distribution Component (MFM-η)": "模式保真度指标分布分量（MFM-η）",
    "Model Fidelity Metric (MFM)": "模式保真度指标（MFM）",
    "Index of Agreement (IOA)": "一致性指数（IOA）",
    "Normalized Bias Score (nBiasScore)": "归一化偏差评分（nBiasScore）",
    "Normalized RMSE Score (nRMSEScore)": "归一化均方根误差评分（nRMSEScore）",
    "Normalized Phase Score (nPhaseScore)": "归一化相位评分（nPhaseScore）",
    "Normalized Interannual Variability Score (nIAVScore)": "归一化年际变异评分（nIAVScore）",
    "Normalized Spatial Score (nSpatialScore)": "归一化空间评分（nSpatialScore）",
    "Overall Score (OS)": "综合评分（OS）",
    "Normalized Seasonality Score (nSeasonalityScore)": "归一化季节性评分（nSeasonalityScore）",
    "NML Configuration Wizard": "NML 配置向导",
    "Load Config...": "加载配置...",
    "New Config": "新建配置",
    "Back": "上一步",
    "Next": "下一步",
    "Finish": "完成",
    "Run": "运行",
    "Rerun": "重新运行",
    "General": "常规",
    "General Settings": "常规设置",
    "Configure basic project settings and evaluation options": "配置项目基本信息和评估选项",
    "Data Registry": "数据注册表",
    "Browse and edit registered model profiles and reference datasets": "浏览和编辑已注册的模型配置与参考数据集",
    "Simulation Data": "模拟数据",
    "Scan a directory for simulation cases, assign models, and select cases to evaluate": "扫描模拟案例目录、分配模型并选择要评估的案例",
    "Reference Data": "参考数据",
    "Configure reference data sources for each evaluation variable": "为每个评估变量配置参考数据源",
    "Evaluation": "评估变量",
    "Evaluation Items": "评估项目",
    "Select the variables to evaluate": "选择要评估的变量",
    "Biogeochemical Cycles": "生物地球循环",
    "Carbon Cycle": "碳循环",
    "Water Cycle": "水循环",
    "Energy Cycle": "能量循环",
    "Meteorological Fields": "气象场",
    "Atmospheric": "大气",
    "Agriculture": "农业",
    "Human Activities": "人类活动",
    "Water Bodies": "水体",
    "Sediment": "泥沙",
    "Urban": "城市",
    "Metrics": "指标",
    "Select evaluation metrics": "选择评估指标",
    "Basic Metrics": "基础指标",
    "Correlation": "相关性",
    "Efficiency": "效率指标",
    "Hydrology": "水文指标",
    "Other": "其他",
    "Scores": "评分",
    "Select scoring methods": "选择评分方法",
    "ILAMB Scoring System": "ILAMB 评分体系",
    "Comparisons": "对比分析",
    "Select comparison visualizations and analyses": "选择对比可视化与分析方法",
    "Diagrams": "图解",
    "Plots": "绘图",
    "Aggregation": "聚合",
    "Statistics": "统计分析",
    "Select statistical analyses": "选择统计分析方法",
    "Basic Statistics": "基础统计",
    "Advanced Statistics": "高级统计",
    "Runtime Environment": "运行环境",
    "Configure where OpenBench will run - locally on this machine or on a remote server.": "配置 OpenBench 在本机或远程服务器上运行。",
    "Preview & Run": "预览并运行",
    "Preview & Export": "预览并导出",
    "Review generated configuration and export files": "检查生成的配置并导出文件",
    "Run Monitor": "运行监控",
    "Run & Monitor": "运行与监控",
    "Monitor evaluation progress": "监控评估进度",
    "Project Information": "项目信息",
    "Project Name:": "项目名称：",
    "Project name (e.g., Initial_test)": "项目名称（例如 Initial_test）",
    "Output Directory:": "输出目录：",
    "Confirm": "确认",
    "Spatial-Temporal Settings": "时空设置",
    "Year Range:": "年份范围：",
    "Min Year Threshold:": "最少年数阈值：",
    "Minimum number of years of valid data required": "有效数据所需的最少年数",
    "Streamflow HII maximum": "径流人类影响指数上限",
    "CaMa gauge allocation:": "CaMa 测站匹配：",
    (
        "For streamflow and sediment gauges, multi uses both allocated cells when available. "
        "Single uses the first cell for both area screening and sampling."
    ): "径流和泥沙站点有两个匹配格时，multi 联合使用两格。single 只用第一格筛选面积和提取模拟值。",
    (
        "Retain Streamflow stations whose Human Impact Index is at most this value. "
        "Requires HII in the reference data. Stations with missing or invalid HII are excluded."
    ): "保留人类影响指数不高于此值的径流站点。参考数据须含 HII，缺测和无效值会被排除。",
    "Latitude Range:": "纬度范围：",
    "Longitude Range:": "经度范围：",
    "The native reader handles timestamps for this output.": "此类输出由原生读取器处理时间戳。",
    "Time Position:": "时间戳位置：",
    "Choose where the timestamp falls in the reporting interval. "
    "Use end for the last tick of an interval or the start of the next hour, day, month or year. "
    "Choose instant for a point measurement.": (
        "选择时间戳在统计时段中的位置。start 为期初，center 为中间，end 为期末。"
        "最后一分钟或下一小时、日、月、年的起点均可标记期末。瞬时观测选 instant。"
    ),
    "Time Resolution:": "时间分辨率：",
    "Grid Resolution:": "网格分辨率：",
    "Time Alignment:": "时间对齐：",
    "Timezone:": "时区：",
    "Weight:": "权重：",
    "to": "至",
    "Feature Toggles": "功能开关",
    "Comparison": "对比",
    "Debug Mode": "调试模式",
    "Generate Report": "生成报告",
    "Only Drawing": "仅绘图",
    "Unified Mask": "统一掩膜",
    "Station Plots": "逐站点时序图",
    "Grid (lon × lat)": "网格分辨率（经度 × 纬度）",
    "Time steps": "时间步数",
    "Time steps (estimated)": "时间步数（估算）",
    "Time steps (sample)": "时间步数（抽样）",
    "Time steps (measured)": "时间步数（实测）",
    "File periods": "文件覆盖时段",
    "Missing file periods": "缺失文件时段",
    "Excluded from simulation outputs": "未作为模拟输出读取的文件",
    "Damaged files": "损坏的文件",
    "Standalone HTML": "单文件 HTML",
    "Auto": "自动",
    "Also embed all figures in one shareable HTML file. Large station sets may take longer.": (
        "另生成一个内嵌全部图片、可分享的 HTML 文件。站点较多时耗时较长。"
    ),
    "Auto sizes workers for each task. Streamflow station runs use up to four workers based on available memory.": (
        "自动模式按任务分配进程。径流站点评估根据可用内存最多使用 4 个进程。"
    ),
    "Groupby Options": "分组选项",
    "IGBP Groupby": "按 IGBP 分组",
    "PFT Groupby": "按 PFT 分组",
    "Climate Zone Groupby": "按气候区分组",
    "Performance Settings": "性能设置",
    "Compress NetCDF outputs": "压缩 NetCDF 输出",
    "Compression Level:": "压缩级别：",
    "Multi-file Combine:": "多文件合并：",
    "Auto Min Files:": "自动合并最少文件数：",
    "Auto Max Batch:": "自动合并最大批次：",
    "Memory Fraction:": "内存占比：",
    "Enable dask.distributed": "启用 dask.distributed",
    "Workers:": "工作进程数：",
    "Threads/Worker:": "每个进程的线程数：",
    "Use processes": "使用多进程",
    "Memory Limit:": "内存限制：",
    "Search...": "搜索...",
    "Select All": "全选",
    "Deselect All": "取消全选",
    "Select None": "全不选",
    "Models": "模型",
    "Model Profile": "模型配置",
    "Reference Dataset": "参考数据集",
    "Reference Datasets": "参考数据集",
    "+ New Model": "+ 新建模型",
    "+ New Dataset": "+ 新建数据集",
    "+ Add Variable": "+ 添加变量",
    "+ Add Fallback": "+ 添加备用变量",
    "Import": "导入",
    "Import Selected": "导入所选项",
    "Delete": "删除",
    "Remove Selected": "移除所选项",
    "Edit Variable...": "编辑变量...",
    "Revert": "还原",
    "Save": "保存",
    "Save As...": "另存为...",
    "Name:": "名称：",
    "Description:": "描述：",
    "Variables:": "变量：",
    "Choose the parent of Grid and Station. If it is missing, Scan asks before creating it. "
    "Enable Zenodo downloads below. An explicit project data root takes precedence.": (
        "请选择 Grid 和 Station 的上级目录。若目录不存在，扫描时会询问是否创建。可在下方启用 Zenodo 下载。"
        "项目中明确指定的数据根目录优先。"
    ),
    "Use the parent of Grid and Station instead?": "改用 Grid 和 Station 的上级目录吗？",
    "Create Reference Folder": "创建参考数据目录",
    "This folder does not exist. Create it?": "此目录不存在，是否创建？",
    "This remote folder does not exist. Create it?": "此远程目录不存在，是否创建？",
    "Candidate folders": "候选数据集目录数",
    "Choose a folder containing several cases, one case, or its history folder with NetCDF output.": (
        "可选择包含多个案例的目录、单个案例目录，或存放 NetCDF 输出的 history 目录。"
    ),
    "Prepare station data": "准备站点数据",
    "station fulllist is missing": "缺少站点清单，请指定 fulllist 或准备站点数据。",
    "Preparing the selected stations reads and merges files. Continue?": "准备所选站点数据需要读取并合并文件。继续吗？",
    "Years unknown": "年份未知",
    "Model unresolved": "未识别模型",
    "Sampled headers only. Other fields may be present.": "仅抽查了部分文件头，其他文件可能还包含更多变量。",
    "Direct": "可直接读取",
    "Computable": "可计算",
    "Missing": "缺失",
    "Unknown": "未知",
    "Partial": "部分年份有数据",
    "Partial + Zenodo": "部分年份有数据 + Zenodo",
    "Unavailable": "不可用",
    "No overlapping years": "年份无交集",
    "Invalid file": "文件异常",
    "Missing variable": "变量缺失",
    "Grid previews use filenames. Merged station previews check fields and time endpoints. "
    "Zenodo indicates catalog support only.": (
        "格点数据按文件名预览。合并站点数据检查变量和起止时间。Zenodo 仅表示内置清单支持下载。"
    ),
    "Grid previews use filenames. Merged station previews check fields and time endpoints. "
    "Zenodo indicates a project mapping only.": (
        "格点数据按文件名预览。合并站点数据检查变量和起止时间。Zenodo 仅表示项目已配置下载来源。"
    ),
    "Remote OpenBench cannot preview custom Zenodo settings. Availability is unknown.": (
        "远端 OpenBench 无法预览自定义 Zenodo 配置，可用性未知。"
    ),
    "Remote OpenBench lacks reference preview. Availability is unknown.": (
        "远端 OpenBench 不支持参考数据预览，可用性未知。"
    ),
    "Reference preview failed. Use openbench check to verify availability.": (
        "参考数据预览失败，请用 openbench check 核实可用性。"
    ),
    "Remote OpenBench lacks quick scan. Only filenames were checked. Confirm the model and station layout.": (
        "远端 OpenBench 不支持快速扫描，仅检查了文件名。请核对模型和站点目录结构。"
    ),
    "Preview limit reached. Narrow the simulation root for more results.": (
        "已达到预览上限，请选择更具体的模拟目录查看更多结果。"
    ),
    "Some directories were unreadable. Check permissions before using this preview.": (
        "部分目录无法读取，请先检查访问权限再使用预览结果。"
    ),
    "No NetCDF simulation cases found under:": "以下目录未发现 NetCDF 模拟案例",
    "No Cases Found": "未发现模拟案例",
    "Scanned root:": "扫描根目录",
    "The selected remote root does not exist.": "所选的远程根目录不存在。",
    "No datasets found here. The project's custom Zenodo settings still apply.": (
        "此目录中未发现数据集。项目的自定义 Zenodo 配置仍然有效。"
    ),
    "No datasets found here. Zenodo downloads are enabled for supported datasets.": (
        "此目录中未发现数据集。已为支持的参考数据集启用 Zenodo 下载。"
    ),
    "Reference Scan Root": "参考数据扫描根目录",
    "Directory to scan for reference datasets (e.g., /Volumes/work/Reference)": "用于扫描参考数据集的目录（例如 /Volumes/work/Reference）",
    "Browse": "浏览",
    "Browse...": "浏览...",
    "Scan": "扫描",
    "Scan Directory": "扫描目录",
    "Scan for Datasets": "扫描数据集",
    "Download missing reference data from Zenodo when running": "运行时从 Zenodo 下载缺失的参考数据",
    "Use local files first. Download missing files for supported references into their data directories.": (
        "优先使用本地文件。对于支持下载的参考数据，将缺失文件下载到相应的数据目录。"
    ),
    "This project uses a custom Zenodo configuration. Edit it in the YAML file.": (
        "本项目使用自定义 Zenodo 配置，请在 YAML 文件中修改。"
    ),
    "Scan for Cases": "扫描案例",
    "Validate Data": "验证数据",
    "Dataset:": "数据集：",
    "Manage datasets in Data Registry": "在数据注册表中管理数据集",
    "Manage models in Data Registry": "在数据注册表中管理模型",
    "No evaluation items selected. Please go back and select items.": "尚未选择评估项目，请返回选择。",
    "Optional Overrides for Selected Cases": "所选案例的可选覆盖设置",
    "Execution Mode": "执行模式",
    "Mode:": "模式：",
    "Local": "本地",
    "Local Python Environment": "本地 Python 环境",
    "Remote Python Environment": "远程 Python 环境",
    "Remote Server": "远程服务器",
    "Parallel Processing": "并行处理",
    "CPU Cores:": "CPU 核心数：",
    "Conda Env:": "Conda 环境：",
    "Conda:": "Conda：",
    "Python:": "Python：",
    "Host:": "主机：",
    "Auth:": "认证：",
    "Status:": "状态：",
    "Node:": "节点：",
    "SSH Key": "SSH 密钥",
    "SSH Agent / Default Keys": "SSH 代理 / 默认密钥",
    "None (internal trust)": "无（内部信任）",
    "Save Settings": "保存设置",
    "Load Settings": "加载设置",
    "Reset": "重置",
    "Detect": "检测",
    "Connect": "连接",
    "Disconnect": "断开连接",
    "Refresh": "刷新",
    "Install": "安装",
    "Path:": "路径：",
    "Root directory:": "根目录：",
    "Password": "密码",
    "Compute Node (Optional)": "计算节点（可选）",
    "Progress": "进度",
    "Resources": "资源",
    "Log Output": "日志输出",
    "Stop": "停止",
    "Open Output Folder": "打开输出目录",
    "Download Folder to Local...": "下载目录到本地...",
    "Copy to Clipboard": "复制到剪贴板",
    "Retry": "重试",
    "Synced": "已同步",
    "Close": "关闭",
    "Cancel": "取消",
    "OK": "确定",
    "&OK": "确定",
    "&Yes": "是",
    "&No": "否",
    "Yes": "是",
    "No": "否",
    "New": "新建",
    "Registered": "已注册",
    "Unregistered": "未注册",
    "Open": "打开",
    "Export": "导出",
    "Select": "选择",
    "Advanced": "高级设置",
    "Register/Update Selected": "注册/更新所选项",
    "Scanning": "正在扫描",
    "Downloading": "正在下载",
    "Preparing...": "正在准备...",
    "Validating Data...": "正在验证数据...",
    "Data Validation Results": "数据验证结果",
    "Reference Datasets Found": "发现参考数据集",
    "Confirm Scan Results": "确认扫描结果",
    "Model / Routing source": "模型 / 汇流来源",
    "Choose routing source...": "选择汇流来源…",
    "Choose a routing source for this case.": "请为该案例选择汇流来源。",
    "Select cases to run and assign models:": "选择要运行的案例并分配模型：",
    "Variable Mapping": "变量映射",
    "Variable Mappings": "变量映射",
    "Variable name:": "变量名称：",
    "NC varname:": "NC 变量名：",
    "Unit:": "单位：",
    "Compute:": "计算表达式：",
    "Fallback Variables": "备用变量",
    "Edit Variable Mapping": "编辑变量映射",
    "Add Fallback Variable": "添加备用变量",
    "Import Variables from NetCDF": "从 NetCDF 导入变量",
    "NC file:": "NC 文件：",
    "Path to .nc file": ".nc 文件路径",
    "Variable": "变量",
    "Variables": "变量",
    "Dataset": "数据集",
    "Resolution": "分辨率",
    "Type": "类型",
    "Files": "文件",
    "Data Source": "数据源",
    "Status": "状态",
    "Inspecting": "正在检查",
    "Inspecting selected reference datasets...": "正在检查所选参考数据集...",
    "Case": "案例",
    "Path": "路径",
    "Model": "模型",
    "Model required": "需要选择模型",
    "No Models": "没有可用模型",
    "Register a model in Data Registry first.": "请先在数据注册表中注册模型。",
    "Select Model": "选择模型",
    "Model:": "模型：",
    "Select Model...": "选择模型...",
    "Change Model...": "更换模型...",
    "Model Settings": "模型设置",
    "Data Type:": "数据类型：",
    "File Matching (Advanced)": "文件匹配规则（高级）",
    "Prefix:": "前缀：",
    "Suffix:": "后缀：",
    "Variable Name in File": "文件中的变量名",
    "Units": "单位",
    "Dimensions": "维度",
    "New Model Definition": "新建模型定义",
    "Model Information": "模型信息",
    "Model Name:": "模型名称：",
    "Define variable names and units for each evaluation variable:": "为每个评估变量定义变量名和单位：",
    "Error": "错误",
    "Success": "成功",
    "Failed": "失败",
    "Complete": "完成",
    "Exit": "退出",
    "No Selection": "未选择",
    "No Data": "无数据",
    "No Path": "未指定路径",
    "Invalid Path": "路径无效",
    "Invalid File": "文件无效",
    "Validation Failed": "验证失败",
    "Validation Error": "验证错误",
    "Scan Failed": "扫描失败",
    "Scan Incomplete": "扫描未完成",
    "Scan Complete": "扫描完成",
    "No datasets found here. Enable Zenodo downloads to select supported datasets.": (
        "此目录中未发现数据集。勾选 Zenodo 下载选项后，即可选择支持下载的参考数据集。"
    ),
    "No supported reference datasets found.": "未发现受支持的参考数据集。",
    "Save Failed": "保存失败",
    "Export Error": "导出错误",
    "Not Connected": "未连接",
    "Not connected": "未连接",
    "Connected": "已连接",
    "Connecting...": "正在连接...",
    "Cancelled": "已取消",
    "Already Running": "已在运行",
    "Evaluation Running": "评估正在运行",
    "Load Configuration": "加载配置",
    "Load Configuration from Remote Server": "从远程服务器加载配置",
    "Save runtime settings to a file": "将运行设置保存到文件",
    "Load runtime settings from a file": "从文件加载运行设置",
    "Clear cached settings and reset to defaults": "清除缓存设置并恢复默认值",
    "Number of CPU cores to use for parallel processing": "用于并行处理的 CPU 核心数",
    "Refresh conda environments": "刷新 Conda 环境",
    "Auto-detect Python interpreters": "自动检测 Python 解释器",
    "Browse for Python interpreter": "浏览并选择 Python 解释器",
    "Path to OpenBench installation directory": "OpenBench 安装目录路径",
    "Browse for OpenBench installation directory": "浏览 OpenBench 安装目录",
    "Install OpenBench from GitHub": "从 GitHub 安装 OpenBench",
    "Click to select or type user@host": "点击选择或输入 user@host",
    "Connect to SSH server": "连接 SSH 服务器",
    "Disconnect from SSH server": "断开 SSH 服务器连接",
    "Save password (encrypted)": "保存密码（加密）",
    "Connect to compute node via SSH": "通过 SSH 连接计算节点",
    "Disconnect from compute node": "断开计算节点连接",
    "Node password": "节点密码",
    "Path to SSH key for compute node": "计算节点 SSH 密钥路径",
    "Refresh conda environments from remote server": "刷新远程服务器的 Conda 环境",
    "Create new OpenBench conda environment": "创建新的 OpenBench Conda 环境",
    "Detect Python interpreters on remote server": "检测远程服务器上的 Python 解释器",
    "Enter Python path on remote server manually": "手动输入远程服务器上的 Python 路径",
    "Browse remote server for OpenBench installation path": "浏览远程服务器上的 OpenBench 安装路径",
    "Install OpenBench on remote server": "在远程服务器上安装 OpenBench",
    "Simulation root directory (e.g. /data/Simulation)": "模拟数据根目录（例如 /data/Simulation）",
    "List subdirectories that contain NetCDF simulation output": "列出包含 NetCDF 模拟输出的子目录",
    "Check that simulation files exist": "检查模拟文件是否存在",
    "Scan the data root directory for reference datasets and register new ones": "扫描参考数据根目录并注册或更新数据集",
    "Check files, variable names, time and spatial ranges for all data sources": "检查所有数据源的文件、变量名以及时间和空间范围",
    "Edit variable names, units, file patterns and station mapping": "编辑变量名、单位、文件规则和站点映射",
    "Native ID fields (verify station mapping)": "原生编号字段（请核实站点映射）",
    "No explicit mapping": "不指定映射",
    "Station CSV or RouteLink.nc": "站点对应表 CSV 或 RouteLink.nc",
    "Verified shared IDs": "已核实两侧使用同一编号",
    "Station mapping:": "站点映射：",
    "Simulation ID field:": "模拟编号字段：",
    "Mapping file:": "对应表文件：",
    "Reference ID field:": "参考编号字段：",
    "Leave blank for outlet coordinates in CSV": "CSV 使用出口格心坐标时留空",
    "Absolute path or relative to simulation root": "绝对路径或相对于模拟根目录的路径",
}


def translate_text(text: str, language: str = ENGLISH) -> str:
    """Translate a GUI string while leaving user data and unknown text intact."""
    if language != CHINESE or not text:
        return text
    if text in ZH_CN:
        return ZH_CN[text]

    match = re.fullmatch(r"Step (\d+) of (\d+)", text)
    if match:
        return f"第 {match.group(1)} 步，共 {match.group(2)} 步"
    match = re.fullmatch(r"Version (.+)", text)
    if match:
        return f"版本 {match.group(1)}"
    match = re.fullmatch(r"Model: (.+)", text)
    if match:
        return f"模型：{match.group(1)}"
    match = re.fullmatch(r"Selected: (\d+)(?: / (\d+))?", text)
    if match:
        suffix = f" / {match.group(2)}" if match.group(2) else ""
        return f"已选择：{match.group(1)}{suffix}"
    if text.startswith("Candidate folders · "):
        return ZH_CN["Candidate folders"] + text[len("Candidate folders") :]
    match = re.fullmatch(r"Found <b>(\d+)</b> cases\. Variables not inspected\.", text)
    if match:
        return f"发现 <b>{match.group(1)}</b> 个案例。未检查变量。"
    match = re.fullmatch(
        r"Found <b>(\d+)</b> cases with <b>(\d+)</b> NC variables\.(?:\n| <span style='color:orange'>(No model auto-detected\.)</span>)?",
        text,
    )
    if match:
        warning = "<span style='color:orange'>未自动识别模型。</span>" if match.group(3) else ""
        return f"发现 <b>{match.group(1)}</b> 个案例，共 <b>{match.group(2)}</b> 个 NetCDF 变量。{warning}"
    match = re.fullmatch(r"Registered datasets found in this folder: (\d+)", text)
    if match:
        return f"此目录中已注册的数据集数量为 {match.group(1)}"
    match = re.fullmatch(r"Registry: (\d+) datasets available", text)
    if match:
        return f"注册表：可用数据集 {match.group(1)} 个"
    match = re.fullmatch(r"Registered/updated (\d+) dataset\(s\)\.", text)
    if match:
        return f"已注册/更新 {match.group(1)} 个数据集。"
    match = re.fullmatch(
        r"Registered/updated (\d+) dataset\(s\)\.\nThey are now available in the dropdown menus below\.", text
    )
    if match:
        return f"已注册/更新 {match.group(1)} 个数据集。\n现在可在下方的下拉菜单中选择。"
    match = re.fullmatch(
        r"<b>(\d+) dataset group\(s\)</b> found in the reference data directory\.\n"
        r"Select which to register or update in the OpenBench registry\.",
        text,
    )
    if match:
        return f"在参考数据目录中发现 <b>{match.group(1)} 个数据集组</b>。\n请选择要注册或更新的项目。"
    match = re.fullmatch(r"Validation complete: (\d+) passed, (\d+) failed", text)
    if match:
        return f"验证完成：通过 {match.group(1)} 项，失败 {match.group(2)} 项"
    match = re.fullmatch(r"\(Available: (.+)\)", text)
    if match:
        return f"（可用：{match.group(1)}）"
    return text


class LanguageManager(QObject):
    """Persist the selected language and retranslate visible Qt widgets."""

    language_changed = Signal(str)

    def __init__(self, parent=None, user_dir: str | Path | None = None, persist: bool = True):
        super().__init__(parent)
        self._user_dir = user_dir
        self._persist = persist
        saved = load_user_settings(user_dir).get(LANGUAGE_KEY) if persist else ENGLISH
        self.language = saved if saved in {ENGLISH, CHINESE} else ENGLISH

    def set_language(self, language: str) -> None:
        """Set, save, and apply a supported language."""
        language = language if language in {ENGLISH, CHINESE} else ENGLISH
        if language == self.language:
            return
        self.language = language
        if self._persist:
            try:
                settings = load_user_settings(self._user_dir)
                settings[LANGUAGE_KEY] = language
                save_user_settings(settings, self._user_dir)
            except OSError as exc:
                logger.warning("Could not save GUI language preference: %s", exc)
        self.language_changed.emit(language)
        app = QApplication.instance()
        if app:
            for widget in app.topLevelWidgets():
                self.apply(widget)

    def toggle(self) -> None:
        """Switch between English and Simplified Chinese."""
        self.set_language(CHINESE if self.language == ENGLISH else ENGLISH)

    def apply(self, root: QWidget) -> None:
        """Retranslate a widget tree without changing unknown or user-provided text."""
        for widget in [root, *root.findChildren(QWidget)]:
            if not widget.property("i18n_skip"):
                self._translate_widget(widget)

    def eventFilter(self, watched, event):  # noqa: N802 - Qt API name
        if event.type() == QEvent.Show and isinstance(watched, QWidget) and not watched.property("i18n_skip"):
            self._translate_widget(watched)
        return super().eventFilter(watched, event)

    def _translate_widget(self, widget: QWidget) -> None:
        self._translate_property(widget, "window_title", widget.windowTitle, widget.setWindowTitle)
        self._translate_property(widget, "tooltip", widget.toolTip, widget.setToolTip)

        if isinstance(widget, QAbstractButton):
            self._translate_property(widget, "text", widget.text, widget.setText)
        elif isinstance(widget, QAbstractSpinBox):
            self._translate_property(widget, "special_value", widget.specialValueText, widget.setSpecialValueText)
        elif isinstance(widget, QLabel):
            self._translate_property(widget, "text", widget.text, widget.setText)
        elif isinstance(widget, QGroupBox):
            self._translate_property(widget, "title", widget.title, widget.setTitle)

        if isinstance(widget, QComboBox) and widget.property("i18n_reference_status"):
            # Store English labels with the items so repopulating a combo cannot
            # mix up translations or alter its selected dataset.
            source_role = int(Qt.UserRole) + 100
            for index in range(widget.count()):
                source = widget.itemData(index, source_role)
                if source is None:
                    source = widget.itemText(index)
                    widget.setItemData(index, source, source_role)
                label = re.sub(
                    r"\[(Local|Partial|Partial \+ Zenodo|Unknown|Unavailable|No overlapping years|Invalid file|Missing variable)\]",
                    lambda match: "[" + translate_text(match.group(1), self.language) + "]",
                    source,
                )
                if widget.itemText(index) != label:
                    widget.setItemText(index, label)
        if isinstance(widget, QLineEdit):
            self._translate_property(widget, "placeholder", widget.placeholderText, widget.setPlaceholderText)
        if isinstance(widget, QTabWidget):
            for index in range(widget.count()):
                self._translate_property(
                    widget,
                    f"tab_{index}",
                    lambda index=index: widget.tabText(index),
                    lambda value, index=index: widget.setTabText(index, value),
                )
        if isinstance(widget, QListWidget) and widget.property("i18n_items"):
            for index in range(widget.count()):
                self._translate_item(widget.item(index))
        if isinstance(widget, QTreeWidget) and widget.property("i18n_items"):
            pending = [widget.topLevelItem(index) for index in range(widget.topLevelItemCount())]
            while pending:
                item = pending.pop()
                for column in range(item.columnCount()):
                    self._translate_item(item, column)
                pending.extend(item.child(index) for index in range(item.childCount()))
        if isinstance(widget, (QTableWidget, QTreeWidget)):
            for index in range(widget.columnCount()):
                item = widget.horizontalHeaderItem(index) if isinstance(widget, QTableWidget) else widget.headerItem()
                if item is not None:
                    self._translate_item(item, index if isinstance(widget, QTreeWidget) else 0)

    def _translate_property(self, obj, key: str, getter, setter) -> None:
        current = getter()
        if not current:
            return
        source_key = f"_i18n_source_{key}"
        rendered_key = f"_i18n_rendered_{key}"
        source = obj.property(source_key)
        rendered = obj.property(rendered_key)
        if source is None or (rendered is not None and current != rendered):
            source = current
            obj.setProperty(source_key, source)
        translated = translate_text(source, self.language)
        if current != translated:
            setter(translated)
        obj.setProperty(rendered_key, translated)

    def _translate_item(self, item, column: int = 0) -> None:
        source_role = int(Qt.UserRole) + 100
        rendered_role = source_role + 1
        current = item.text(column) if hasattr(item, "columnCount") else item.text()
        source = item.data(column, source_role) if hasattr(item, "columnCount") else item.data(source_role)
        rendered = item.data(column, rendered_role) if hasattr(item, "columnCount") else item.data(rendered_role)
        if source is None or (rendered is not None and current != rendered):
            source = current
            if hasattr(item, "columnCount"):
                item.setData(column, source_role, source)
            else:
                item.setData(source_role, source)
        translated = translate_text(source, self.language)
        if hasattr(item, "columnCount"):
            item.setText(column, translated)
            item.setData(column, rendered_role, translated)
        else:
            item.setText(translated)
            item.setData(rendered_role, translated)


def get_language_manager() -> LanguageManager:
    """Return the QApplication-wide language manager."""
    app = QApplication.instance()
    if app is None:
        raise RuntimeError("QApplication must exist before creating the language manager")
    manager = getattr(app, "_openbench_language_manager", None)
    if manager is None:
        manager = LanguageManager(app)
        app._openbench_language_manager = manager
        app.installEventFilter(manager)
    return manager
