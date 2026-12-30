# OpenBench 站点参考数据

向导、GUI 和 YAML 使用同一个来源名。内置标准合并文件去掉末尾的 _full.nc 后即为来源名。保留文件名中的大小写、变量写法和频率标签。不同来源提供同名文件时，来源名末尾增加来源标识，原始 NetCDF 不改名。

| 文件 | 来源名 | 评估变量 |
|---|---|---|
| OpenBench_LakeArea_Monthly_full.nc | OpenBench_LakeArea_Monthly | Lake_Water_Area |
| OpenBench_LakeLevel_Daily_full.nc | OpenBench_LakeLevel_Daily | Lake_Water_Level |
| OpenBench_Sensible_Heat_Native_full.nc | OpenBench_Sensible_Heat_Native | Sensible_Heat |
| OpenBench_Sensible_Heat_Hourly_full.nc | OpenBench_Sensible_Heat_Hourly_FLUX | Sensible_Heat |

四个土壤水分文件使用 Surface_Soil_Moisture.nc 或 Root_Zone_Soil_Moisture.nc。其来源名补齐 OpenBench_ 和 Daily，浅层产品另标 CEMADEN、ISMN 或 SONTE。

旧版按来源和频率分组的配置会按评估变量映射到对应文件。旧版分站文件继续使用 CSV。自行指定的其他来源和文件名不变。

## 按需下载

已有项目在 reference 下设置 zenodo: auto。OpenBench 优先读取本地文件，缺少时按所选来源下载合并 NetCDF 并校验，无需另配 CSV。可用来源包括三套 Urban-PLUMBER、两套 PLUMBER2、两个频率的 Streamflow Lite、三个频率的 Sediment、SnowWE、ResOpsUS、USGS_PR_Hourly 和 Transpiration_GLEAM_hybird。

## SnowWE 逐日雪水当量

```yaml
reference:
  zenodo: auto
  Snow_Water_Equivalent: OpenBench_Snow_Water_Equivalent_Daily
```

在参考根目录的 Station/Water/Snow_Water_Equivalent/Daily 下，默认优先使用本地 OpenBench_Snow_Water_Equivalent_Daily_full.nc（19,298 站），其次使用同目录的 OpenBench_Snow_Water_Equivalent_Daily_dist.nc（17,541 站）。两者只列为一个来源，不合并站点。本地都缺少时，OpenBench 下载 [SnowWE 公开包](https://doi.org/10.5281/zenodo.25783283)，校验 ZIP 和内部 NetCDF 的 SHA-256，只安装公开版 NetCDF。手动安装时请将 ZIP 根目录的 _dist.nc 解压到上述目录。CSV 包含来源信息，无需填写站点清单。

0.2.0 的日时间轴从 1928 年 1 月 1 日到 2025 年 7 月 31 日，正午标记当日，单位为毫米水当量。完整版首个有效值在 1928 年 3 月 19 日，公开版首个有效值在 1935 年 3 月 22 日。各站有效期不同。公开版含 11,062 条 NH-SWE 雪深推算序列，另有 4,349 条 NorSWE 和 2,130 条 CanSWE 序列。使用 measurement_type 区分推算值和不同类型的观测。引用时请保留包内 ATTRIBUTION.txt 指明的署名，逐站核对 source_license 和 source_license_url。

## ResOpsUS 水库日数据

[CoLM 水库示例](colm-resopsus.yaml)中的三个来源共用[一个下载文件](https://doi.org/10.5281/zenodo.25779928)。可单选或合选。手动安装时，将 OpenBench_ResOpsUS_Daily_full.nc 放在参考根目录下的 Station/Anth/Dam/ResOpsUS。已有的同名 _dist.nc 精简版仍可本地使用。

| 来源 | 变量 | 有效水库数 | 首末有效日期 |
|---|---|---:|---|
| OpenBench_ResOpsUS_Inflow_Daily | Dam_Inflow（m³/s） | 315 | 1884-01-01 至 2021-03-15 |
| OpenBench_ResOpsUS_Outflow_Daily | Dam_Outflow（m³/s） | 518 | 1869-01-01 至 2021-03-14 |
| OpenBench_ResOpsUS_Storage_Daily | Dam_Water_Storage（m³） | 625 | 1900-01-01 至 2021-01-31 |

文件共收录 662 座水库。表中日期取各水库的并集，2021 年仅覆盖部分日期。保留 [ResOpsUS v2](https://doi.org/10.5281/zenodo.6612040) 的原始日期，正午只用于标记日期。各机构的日界和时区未知。数据保留负入流，剔除负出流和负蓄水量，不填补缺测。

使用原生水库编号时，示例将匹配状态为 matched 的 resops_grand_id 对应到模拟文件的 resv_GRAND_ID。upstream_area 取自 [GRanD v1.3](https://www.globaldamwatch.org/grand/) 的汇水面积 CATCH_SKM，单位为 km²。[CaMa-Flood](https://global-hydrodynamics.github.io/CaMa-Flood/) 的匹配字段记录 3、6、15 角分河网的格点坐标、上游面积及分配误差，分别有 651、618、496 座水库具备匹配坐标。使用这些辅助字段时请分别引用相应来源。

## Urban-PLUMBER 城市通量塔

[OpenBench 下载记录](https://doi.org/10.5281/zenodo.25779406)将三个频率分别存放。同一频率选择多个变量只下载一个 NetCDF。新项目只列出三个频率。旧 YAML 中的 UrbanFlux_30min、UrbanFlux_Hourly、UrbanFlux_Daily 和 35 个分变量来源继续读取原文件。切换到新版时请在 reference 段使用新名称。

~~~yaml
reference:
  zenodo: auto
  Sensible_Heat: Urban-PLUMBER_Hourly
  Latent_Heat: Urban-PLUMBER_Hourly
~~~

| 来源名 | UTC 标签年份 | 站号 / 物理塔 | 时标 | 可选变量数 |
|---|---|---:|---|---:|
| Urban-PLUMBER_30min | 2003–2020 | 17 / 16 | 半小时中点 | 12 |
| Urban-PLUMBER_Hourly | 2002–2020 | 21 / 20 | 小时中点 | 13 |
| Urban-PLUMBER_Daily | 2002–2020 | 21 / 20 | 当日零点 | 13 |

两个 Minneapolis 站号对应同一塔的不同风向扇区。各站时段不同，半小时数据保留了原始空档。聚合时要求至少 80% 的预期样本通过质控。手动安装时，在 Station/Anth/Urban/UrbanFlux 下的 30min、hourly 或 daily 目录放入与来源同名的 .nc 文件。同名 CSV 用于查看站点范围，评估直接读取文件内的站号和坐标。

感热读取 H。Latent_Heat 和 Urban_Latent_Heat_Flux 均读取 LE，汇总时避免重复计权。其余映射包括上下行短波和长波、降水、气压、比湿、气温和风速。半小时降雪没有有效观测，小时与日降雪只有 JP-Yoyogi 有效。日上行短波仅 FI-Kumpula 有效。WindDir 和 Qtau 保留在文件中，当前没有对应的标准评估项。

数据基于 [Urban-PLUMBER v1](https://doi.org/10.5281/zenodo.7104984) 的清洗观测制作，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。使用时请引用 [Lipson 等的数据论文](https://doi.org/10.5194/essd-14-5157-2022)和所用站点的文献，并说明筛选和聚合步骤。

## 历史站点蒸腾观测

Canopy_Transpiration 选择 Transpiration_GLEAM_hybird 时，读取 [Koppa 等研究](https://doi.org/10.5281/zenodo.5886608)使用的 SAPFLUXNET 观测。GLEAM_Hybird 是历史目录名。文件中的 et 表示蒸腾，按树冠投影面积归一化。与按地面面积输出的模式比较前请确认面积基准。原始单位和日界尚未核实，注册表暂按 mm day-1 解释。

[1.0.1](https://doi.org/10.5281/zenodo.25778660) 在[原版](https://doi.org/10.5281/zenodo.25777717)基础上增加自动下载清单，观测文件相同。日期标签覆盖 2003–2019 年，90 站中 87 站有有效值，2019 年全缺测。手动安装时，将 gleam_history_T_daily.nc 放到 Station/Water/Transpiration/GLEAM_History/records/。

## PLUMBER2 通量塔

FLUXNET_PLUMBER2 提供 1992–2018 年 170 个站点的小时通量。PLUMBER2S 是其中 90 个站点的 1996–2017 年子集。两者的原始观测有重叠，汇总时不要重复计权。每套数据只需一个合并 NetCDF，按变量选取有有效记录的站点。向导仍使用原来源名。

| 评估变量 | 文件字段 | 170 站版有效站数 | 90 站版有效站数 |
|---|---|---:|---:|
| Latent_Heat | Qle_cor | 168 | 90 |
| Sensible_Heat | Qh_cor | 168 | 90 |
| Ground_Heat | Qg | 142 | 89 |
| Net_Radiation | Rnet | 168 | 90 |
| Surface_Upward_SW_Radiation | SWup | 102 | 59 |
| Surface_Upward_LW_Radiation | LWup | 23 | 7 |
| Gross_Primary_Productivity | GPP | 170 | 90 |
| Net_Ecosystem_Exchange | NEE | 170 | 90 |

有效站数按全时段至少一个有限值统计。前六项使用 W m⁻²，后两项使用 µmol CO₂ m⁻² s⁻¹。170 站版中有 27 站未提供能量闭合订正字段，整站使用 Qle 和 Qh。已有订正字段的站点保留其中的缺测值。可按 Qle_cor_source 和 Qh_cor_source 区分来源。

原始半小时或小时观测按固定时差对齐至 UTC，取小时内可用样本的平均值，时标为小时起点。逐小时研究请检查 offset_method 和 offset_review，部分时差由短波辐射及经度估计。原始极值保留。数据来源见 [PLUMBER2 v1.0](https://doi.org/10.25914/5fdb0902607e1) 和 [数据说明](https://doi.org/10.5194/essd-14-449-2022)。

手动安装时，将 OpenBench_FLUXNET_PLUMBER2_Hourly_full.nc 放到 Station/Composite/FLUXNET_PLUMBER2/，或将 OpenBench_PLUMBER2S_Hourly_full.nc 放到 Station/Composite/PLUMBER2S/。两套数据均无需 CSV。复用旧版分站目录时，可用 openbench ref scan --rescan 重新注册，并核对旧站点表的路径和时段。

## 径流和合并站点文件

| 来源名 | 适用范围 |
|---|---|
| OpenBench_Streamflow_Hourly、OpenBench_Streamflow_Daily、OpenBench_Streamflow_Monthly | 本地合并径流，按小时、日或月选择 |
| OpenBench_Sediment_Daily、OpenBench_Sediment_Monthly、OpenBench_Sediment_Annual | 每个频率共用一份文件。优先用本地 full，Zenodo 0.4.0 只提供 dist。月流量、输沙率在 full 中到 2024 年，在 dist 中到 2000 年。月浓度均到 2000 年 |
| OpenBench_Streamflow_Lite_Daily、OpenBench_Streamflow_Lite_Monthly | 可按需下载的 GRDC/WMO 子集，v3 保留 v2 的 HII，补充双格匹配信息 |
| USGS_PR_Hourly | 波多黎各 75 站，2011–2012 年 UTC 整点瞬时流量，可按需下载 |

### CaMa 河网匹配

在 GUI 的通用设置中，用“CaMa 测站匹配”选择 `multi` 或 `single`。导入已有 YAML 后再保存会保留该设置。

`project.cama_allocation_mode` 默认为 `multi`。有两个上游格时，用合计面积误差筛选站点。每个时次分别将两格的流量（Streamflow、Discharge_For_Sediment）或悬沙输沙率（Suspended_Sediment_Load）相加。只有一个匹配格的站点仍按单格读取。水库和按站号匹配的任务不受此选项影响。

CoLM 的悬沙浓度（Suspended_Sediment_Concentration）按同文件、同时次的 `f_discharge` 加权，计算式为 `(C₁Q₁ + C₂Q₂) / (Q₁ + Q₂)`。两格浓度和流量都必须有效，流量均非负且合计大于零。对时段平均值做流量加权只能得到近似值。

如果缺少配套流量，或希望仅按第一格的面积误差筛选并读取该格，在原 YAML 的 project 下设置以下选项。

```yaml
project:
  cama_allocation_mode: single
```

[WRF-Hydro 示例](wrf-hydro-usgs-pr.yaml)按站号匹配，示例河网能匹配 73 站。USGS_PR_Hourly.nc 位于 Station/Water/StreamFlow/Hourly/，可与完整版共存。自动下载只提供观测，模拟文件和 RouteLink 需另备。

17 个旧版独立径流来源已退出内置目录和自动扫描规则。合并版、Lite 与原来源的站点范围可能不同。复现实验时，请用原文件自行注册原来源，并核对站号和时段。

内置的 Urban-PLUMBER、Yuan2011、Rodai2025、GLAST、G-REALM、ReaLSAT 和两份日蒸腾旧产品使用各自登记的完整文件名，无需预先生成 CSV。湖泊文件按 lake 维度上的 lake_id 选择记录。不要把记录行号当成湖泊编号。扫描同时发现新产品和已知旧文件时，会列出跳过的旧路径。仅有旧文件或目录中还有其他用户文件时，仍允许常规发现。

FLUXNET-CH4_Monthly 读取 79 站文件中的 FCH4，保留独立站点表。OpenBench_Wetland_Methane_Emission_Monthly 读取另一份 43 站的湿地派生产品。两者的站点范围、来源和质量单位均不同。

OpenBench_FLUX_Daily 与 Daily_Benchmark 有不同的变量集合。日合成文件提供潜热、净生态系统交换、降水、气压、相对湿度、净辐射、下行短波、气温、风速和蒸散发。

## 新建评估时选择数据源

init 和 GUI 按当前变量核对合并 NetCDF。显式指定站点 CSV 时也会检查该清单。文件齐备且登记年份与项目年份有交集时，优先提供下表中的标准产品。预览读取合并文件的变量名、时间首尾和可用的时间边界，不读观测值。Local 表示文件覆盖所选年份，Partial 表示仅覆盖部分年份。Missing variable 表示缺少变量，No overlapping years 表示年份无交集，Invalid file 表示文件无法读取或字段结构不符。Unknown 表示元数据不足。远程 GUI 采用服务器返回的文件状态。引用下表旧来源名的 YAML 需要重新选择来源。

| 原数据源 | 标准产品 | 选择依据 |
|---|---|---|
| CH4_FluxnetANN | OpenBench_Wetland_Methane_Emission_Monthly | Methane 与 Wetland_Methane_Emission 在这个产品中都读取碳质量通量 Wetland_Methane_Emission。2006–2018 年有 43 个有效站点。保留无闰日历，排除空站和未声明的填充值。 |
| LAI_Yuan2011 | OpenBench_Leaf_Area_Index_8day、OpenBench_Leaf_Area_Index_Monthly | 两个产品各有 331 个站点。请按原始采样频率选择。月产品使用独立提供的月值。 |
| GEBA | OpenBench_Net_Radiation_Monthly 等五个产品 | 净辐射和下行长波优先用通过质控的值。感热和潜热的通量方向尚未核实，未纳入标准产品。 |
| ResOpsUS | OpenBench_ResOpsUS_Inflow_Daily、OpenBench_ResOpsUS_Outflow_Daily、OpenBench_ResOpsUS_Storage_Daily | 使用合并日文件里的水库匹配信息。该文件不含水位。 |
| HydroWeb | 需自行注册 | 没有默认替代产品。请确认水位基准和站点匹配关系。 |

切换旧项目时，请在 YAML 的 reference 下明确修改来源。GEBA 的新站号表示物理站点，旧站号表示时间序列。通过原始序列编号和月份核对后，净辐射和下行长波分别有 292 和 7 个旧值被质控排除。用站点表行数估计有效站点数会高估覆盖率。

### 站点读取与用户扩展

OpenBench 不再附带上述五个专用过滤器。标准合并文件直接使用文件内的站点索引，分站文件可提交 CSV。带河网匹配配置的来源使用通用站点匹配器。更新软件不会修改用户的数据文件、清单和脚本。

如需自定义处理，可在 ~/.openbench/custom/ 或 OPENBENCH_CUSTOM_DIR 下放置与来源同名的 Python 过滤器。过去由 init 安装且校验值仍与 .seeded_defaults.yaml 一致的脚本会被忽略。没有校验记录或用户已修改的脚本仍视为用户扩展。扩展加载或执行失败时会报告错误。缺少请求字段时，不会按文件内的变量顺序替代。

## 添加自己的站点来源

新来源可以直接读取标准合并文件，也可以指定 CSV。以日感热通量 MyTower 为例，把文件放在以下位置。

    Reference/Station/Energy/Sensible_Heat/MyTower/OpenBench_Sensible_Heat_Daily_full.nc

文件中应有唯一的 station_id(station)、lon(station)、lat(station)、带时间单位的 time 和观测变量 H(station, time)。也支持 H(time, station) 和 source_station_id。站号有前导零时请存成字符串。为 H 写入单位和缺测值属性。

在包含 Reference 的目录运行以下命令。第一条仅预览，第二条交互确认注册并保存参考根目录，第三条核对映射。若文件包含 H 和 H_QC 等多个候选，按当前编号选择 H。确认只有一个候选时可使用 --auto。登记后即可在 init 里选择 MyTower。

    openbench ref scan ./Reference --only MyTower --dry-run
    openbench ref scan ./Reference --only MyTower
    openbench ref show MyTower

### 手工定义变量

也可以直接在 ~/.openbench/references/reference_catalog.yaml 中添加以下条目。将 OPENBENCH_REF_ROOT 指向包含 Station 的 Reference 目录，或将 root_dir 写成实际目录。prefix 为去掉 .nc 的文件名。新来源的免 CSV 自动识别使用 OpenBench_*_full.nc 命名。

    MyTower:
      data_type: stn
      years: [2001, 2001]
      tim_res: Day
      data_groupby: Single
      root_dir: ${OPENBENCH_REF_ROOT}/Station/Energy/Sensible_Heat/MyTower
      variables:
        Sensible_Heat:
          varname: H
          varunit: W m-2
          prefix: OpenBench_Sensible_Heat_Daily_full

在项目 YAML 中引用已登记的来源。

    reference:
      Sensible_Heat: MyTower

项目的 reference.overrides 用于覆盖已有来源的设置。添加新来源时先扫描或登记。

### 只选部分站点

在上面的 MyTower 注册条目中，与 root_dir 同级写入 fulllist，指向自选 CSV 的完整路径。也可在首次登记时直接使用命令行。下例将同一份数据的子集单独登记为 MyTowerSubset，subset.csv 放在来源目录。

    openbench ref register MyTowerSubset --root-dir ./Reference/Station/Energy/Sensible_Heat/MyTower --data-type stn --tim-res Day --years 2001 2001 --category Energy --fulllist subset.csv -v "Sensible_Heat:H:W m-2:OpenBench_Sensible_Heat_Daily_full"

清单示例只选站号 002。DIR 指向该站所在的 NetCDF，分站文件可以逐行指定不同文件。

    ID,SYEAR,EYEAR,LON,LAT,DIR
    002,2001,2001,106,34,OpenBench_Sensible_Heat_Daily_full.nc

显式清单优先。仅把 CSV 放在合并文件旁不会自动启用筛选。旧版分站文件继续使用站点表。

登记标准合并文件时会核对站号。纯数字站号忽略前导零进行匹配，因此 001 与 1 并存会被判定为重复。显式清单只能筛选站点，不能决定同一个站号的多条记录应使用哪一条。批量扫描会提示并跳过有冲突的产品，保留原有注册信息。单独登记有冲突的产品会报错。

### 有效站点与缓存

不同命令可复用未变化文件的快速预览信息，深度检查仍读取源文件。一次评估中，同一文件、站点维度和时间设置相同的变量可共享站号、坐标和年份轴。各变量独立统计有效年份。同一合并文件中，直接字段和可确定操作数的公式、备用字段换算可按站点成批读取。每批按时间步数与输入字段数限制大小，最多 64 站。依赖动态字段名、字段是否存在或维度大小的表达式保留逐站处理。

计算指标前，每个模拟和参考组合都会显示双方有预处理文件的站点数、筛选后的站点总数和所选年份范围。例如 53/54 表示 54 个候选站点里有 53 个具备双方输入。年内缺测、有效时刻无交集或样本过少都可能使某项指标的有效站点数进一步减少。

每个组合算完后，运行日志继续报告至少有一对有限值的站点数、双方同时有值的时间步数和首末有效年份。分母按所有已对齐的站点时间步求和。缺少一侧输入或完全没有时间交集的站点不贡献时间步。某站即使只有一个有效配对也计入站数，相关系数等指标可能还需要更多样本。该统计不重复打开站点文件。

run 首次按所选变量分块读取观测，排除全时段缺测或坐标无效的站点，按站记录首末有效年。区间内仍可能有缺测。索引保存在 ~/.openbench/cache/merged-stations，文件更新后自动重建。无法写缓存时仍能评估。结果目录中的站点匹配 CSV 是本次评估输出，不需要预先准备。

例如 GEBA 的 8 份源数据按 sgkey 取并集，合并文件都保留 1,754 站。净长波只取 LWNETR 通过质控的记录，未用上下行长波补算。全时段有值的 4 站在给定年份内仍可能没有有效配对。

## 共享库核验记录（2026-12-22）

共享库 Reference/Station 的 111 个站点产品中，110 个有有效站点。Urban-PLUMBER 半小时降雪全时段无有效记录，内置目录仅提供小时和日降雪产品。在 110 份有效清单中，95 份调整了收录站点或起止年份。共剔除 2,750 条空站记录，修正 290,035 条起止年。跨变量合计 1,004,483 条记录，同一物理站可出现多次。按科学变量逐站核对坐标和有效值后，清单记录每个站的首末有效年，年内仍可能有缺测。原始文件和历史站点清单保留以供追溯。

| GEBA 月产品 | 有效站点 | 有值年份范围 |
|---|---:|---|
| 净辐射 | 197 | 1954–2021 |
| 下行长波 | 103 | 1954–2022 |
| 下行短波 | 1745 | 1922–2022 |
| 净长波 | 4 | 1965–1994 |
| 上行长波 | 18 | 1954–2008 |

另有 ResOpsUS 合并日文件。入流、出流和库容优先用各自的 OpenBench_ResOpsUS 来源，由通用站点匹配器定位水库。该文件缺少水位，不能替代旧水位数据。

## 原始交付数据范围

| 来源 | 本次接入范围 | 主要边界 |
|---|---|---|
| FLUX 站点通量 | 已验收小时、半小时合成产品 | 原始 QC、缺测和逐值来源保留。不把旧日/月产品视作本次重新验收 |
| Urban-PLUMBER | 半小时、小时、日，12 项气象及能量变量 | 保留源时间界限、QC 与聚合性质 |
| CEMADEN、ISMN、SONTE-China | 分来源日土壤水分。ISMN另有根区产品 | 浅层深度依来源。根区按 0–1 m 覆盖规则。这些锁定处理产品没有逐值 QC 附属变量 |
| SWE | 日雪水当量 | 区分直接观测与雪深推算，不将全部值称为直接观测 |
| USGS | 日/月地下水埋深 | 保留井与测量参考信息 |
| ReaLSAT | 月湖面积 | 卫星重建与上游填补信息保留 |
| G-REALM | 日槽中的不规则湖水位观测 | 不进行时间补缺或统一不同湖泊的基准 |
| WSE | 日 EGM2008 水面高程 | 无可靠基准转换的来源主值仍缺测。与其他高程基准比较前需配置软件已有的大地水准面转换 |
| SAPFLUXNET | 小时/日冠层蒸腾 | 树液流推算。日值可由至少 18 个合格小时部分累加 |
| BEFED | 独立日蒸散发 | 发布处理值含发布方补缺。保留源日期标签，物理日界未证实 |
| Filled-LE | 日潜热、净辐射、土壤热 | 源 QC，0 实测、1 再分析或计算、2 补缺。日界未证实 |
| Yuan2011 | 原生 8 日/月 LAI 站点副本 | 卫星提取副本，上游版本及提取链未证实 |
| GEBA | 五项月辐射参考 | 未纳入方向不明的 H/LE/G 标准基准 |
| FLUXNET-CH4-ANN | 月湿地甲烷派生产品 | 不是纯实测。缺原始站名及实测/ANN占比，保留 noleap 时间轴 |
| C3S | 仅已通过独立审计的 2011 年五项小时产品 | 最近小时代表观测，不是小时均值。其他年份仍在后台处理，本次不宣称已完成 |

GLEAM 历史 ET/T 副本、GLAST 模型源记录和 Rodal2025 NPP 测量记录一并存放于资料区，但不注册为普通时序评价参考，GLEAM 缺单位且模型身份未证实。GLAST 单位和物理日界未证实。NPP 没有可直接解释为自然年的标准时间轴。CMA 修复版全量和 ISD 独立流程尚未完成，本次不补造产品。

## 文件与配置

每个来源和频率在对应类别中存放文件，例如 Water/Evapotranspiration/BEFED/daily、Heat/GEBA/monthly、Anth/Urban/UrbanFlux/hourly。NetCDF 从已验收成果逐字节复制，不重采样、不填补、不改单位。诊断与来源附属变量随文件保留，但不会自动列作评价项目。metadata/station-integration-20261031/manifest.json 列出来源路径、SHA256、变量、单位、时间和站点数。其中 destination 相对于 Station 根目录。诊断变量未安装站点列表时，stationListInstalled 为 false。

标准合并产品只需复制相应的 NetCDF。station_lists/openbench_station_new 中的历史清单可供复核。使用显式清单或旧版分站文件时，需同时迁移 CSV 并检查路径。

时间偏移保持为零以保留已有标签。这不将日界未明的来源认定为 UTC 日产品。数据流程核验通过也不代表自动科学批准，选用前仍应阅读来源限制。

## 备份与回退

原 Station 数据另存为 ZIP64 备份，备份位置和核验范围见 metadata/station-integration-20261031/integration-receipt.json。ZIP 使用存储模式，包含原文件和 SHA256 清单。原 NetCDF 通常已压缩，不再二次压缩。

因为原数据保留不变，回退只需停用新增的本机覆盖配置，并按迁移清单处理本次新增文件，不需要用新产品反向覆盖原数据。软件代码变更由 Git 追踪。不要以整目录恢复覆盖其他人的后续修改。
