# MPAS 原生节点和边标量核验

2026-12-22 在本地测试环境使用 OpenBench/Simulation/MPAS 下的 MPAS-CoLM 和 MPAS-NoahMP 两套真实输出，核对固定网格的原生位置、编号、边界掩码、站点取值与最近邻重映射。源文件未修改。

## 读取规则

单个字段使用同一空间轴上的坐标和编号。经纬度为弧度时须保留单位。下表中的边界掩码在文件提供时生效，0 表示内部点，非零或缺测点均不参与取值。另有 valid 时，取两个掩码的有效交集。最近位置无效时不改取邻点。

| 位置 | 维度 | 经纬度 | 原生编号 | 边界掩码 |
|---|---|---|---|---|
| 节点 | nVertices | lonVertex、latVertex | indexToVertexID | bdyMaskVertex |
| 边中心 | nEdges | lonEdge、latEdge | indexToEdgeID | bdyMaskEdge |

快速检查只检查上述掩码的维度与数值类型。深度检查还会核对跨文件的有效位置和原生编号。掩码必须与对应固定空间轴同维。单独提供的网格文件不能仅按维度长度推定位置对应关系。

## 如何复核

1. 读取各案例 2004 年 1 月 1–4 日每天 00 时的 history 文件，使用 xtime 解码时间。取相对涡度 vorticity 的 nVertLevels 首层，索引为 0。逐文件将节点编号和两个坐标轴与 china120.init.nc 逐值比对，完全一致后由验证脚本附上静态 bdyMaskVertex。
2. 从同一案例的 china120.init.nc 直接读取边中心科氏参数 fEdge。这是静态标量，仅核对空间处理。保留文件原有数值和单位标签，不以该样本验证单位换算。
3. 把全部原生位置作为查询点。逐点核对有效点的编号和取值，确认其他位置均未被选中。
4. 在 110°–114°E、30°–34°N 构建 0.5° 经纬网，逐格遍历全部源点，用半正矢公式求球面最近点。将源值与 OpenBench 的 nearest_node、nearest_edge 结果逐时逐格核对。

| 每套案例 | 原生位置数 | 内部位置数 | 排除位置数 | 直接取值数 | 重映射取值数 |
|---|---:|---:|---:|---:|---:|
| 节点涡度，4 时次 | 7,008 | 4,229 | 2,779 | 16,916 | 256 |
| 边中心科氏参数，静态 | 10,404 | 6,253 | 4,151 | 6,253 | 64 |

两套案例均通过，所有选中编号和取值完全一致。这里的查询点来自模式网格，不代表独立观测验证。未自动注册涡度或科氏参数为评价变量，未验证时变边标量。边法向速度 u 即使已经选层，也不能当作普通标量直接抽站。


## MPAS 模式层风矢量

日常评估的 Surface_Wind_Speed 继续使用 10 米风分量 u10、v10。模式层的高度随位置和时间变化，不能据此替代 10 米风。

### 在项目中选择模式层

在已有项目中填写下面的配置片段，按需选择一个或多个变量。MPAS 和 MPAS_CoLM 都使用相同的选层规则。每个模拟案例指定一个从 0 开始的 wind_level。比如有 55 层时，0 选第一层，54 选最后一层。

~~~yaml
evaluation:
  variables:
    - Model_Level_Eastward_Wind
    - Model_Level_Northward_Wind
    - Model_Level_Wind_Speed
simulation:
  China:
    model: MPAS_CoLM
    root_dir: /path/to/MPAS-CoLM
    mpas:
      mesh_file: china120.init.nc
      wind_level: 0
      land_only: false
~~~

另外需要在 reference 中为选中的变量指定已注册且物理高度相符的参考数据。这里没有自动垂直插值。比较多个模式时，层号相同也可能对应不同高度。请先检查层定义，必要时将参考数据插值到各自的模式层。

扫描不会自动选择层号。三个变量仅读取 history 流中的 u。若缺少模式层索引、重建系数、必要的网格信息或有效的时间覆盖，检查会报错。深度检查逐文件核对网格和层数。运行时共用一次边风读取和重建，先计算各时次的风速，再按项目分辨率聚合。输出的年度中间文件在对应变量上记录 level_index，改动层号会重新生成相应缓存。

### 单文件复核

使用 Python 接口时也须显式指定从 0 开始的模式层索引。

~~~python
import xarray as xr
from openbench.data.mpas_wind import reconstruct_wind

with xr.open_dataset("history.2004-01-01_00.00.00.nc", decode_times=False) as history, xr.open_dataset(
    "china120.init.nc", decode_times=False
) as mesh:
    wind = reconstruct_wind(history, mesh, level=0).load()
~~~

两个文件须属于同一网格，单元和边的编号、顺序、弧度坐标及连接关系须相符。处理时从 edgesOnCell 取出各单元的有效边，用网格自带的 coeffs_reconstruct 把法向速度转换到三维直角坐标，再按单元中心经纬度投影到东向和北向。输出的 uReconstructZonal 和 uReconstructMeridional 单位为 m/s。bdyMaskCell 非零的单元保留缺测。

在本地测试环境对 MPAS-CoLM 和 MPAS-NoahMP 各取 2004 年 1 月 1–4 日 00 时的 history 文件。逐文件对照模型已经写出的两个分量。层索引 0、27、54 各有 2,025 个内部单元，共核对 97,200 个分量值，最大绝对差小于 0.000009 m/s。该测试核对重建算法与模型输出的一致性，不涉及气象站观测。

同一组 history 中时变边字段只有法向速度 u，diag 中未找到时变边字段。时变边标量现有测试使用合成场，覆盖时间对齐、边编号变化、掩码、站点取值及最近邻重映射。可以在源码目录运行 python -m tests.test_dynamic_edge_scalar 后接按时间排序的文件列表，先查看候选。确认字段的物理意义后加 --field 和变量名，核对逐站取值。
