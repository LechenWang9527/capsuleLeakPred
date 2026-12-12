# capsuleLeakPred 项目交接文档（Handoff to GPT）

本文档用于将 `capsuleLeakPred`（轮胎硫化机胶囊泄露预测算法研究工程）的当前进展、已对齐业务约束、物理机理发现、代码资产现状、本地数据盘点与下一步接力方案完整移交后续 Agent 接手推进。请首先阅读仓库根目录 `AGENTS.md` 与专题规范文档 `reports/cu412_eda_v1/cycle_segmentation_spec.md`。

## 1. 已对齐的核心业务目标与建模约束

1. **预测对象与报警时机**
   - 业务单元为**单条轮胎的完整硫化周期**（主表行主键在单机台为真实业务 `Barcode`，扩展至多机台时为 `(Workcenter, Barcode)` 联合主键，禁止构造臆造主键覆盖业务条码）。
   - 目标是在压制当前轮胎过程中一旦胶囊发生泄露，于该周期内或结束后立即检出并触发停机换囊报警，阻止继续压制下一条轮胎导致连环报废。

2. **标签定义金标准（严格禁止掺杂维修换囊记录）**
   - 唯一正样本（`label = 1`）：质检判定表 `FC60` 中 `Anom.c. = 60` 且 `Cls. = X/` 的记录（经现场人工复检确认因胶囊破损进水汽/高温介质导致的真实报废胎）。
   - 困难负样本（`label = 0`）：`FC60` 中 `Cls. = O/` 的记录（按产线规则，发现 `X/` 后对其前 3 条连坐封存打 `S/`，复检确认胶囊当时尚未泄露而合格放行的好胎）。
   - 灰区排除：`Cls. = S/`（封存待定）与 `Cls. = R/`（返修）不混入训练集。
   - **绝对红线**：不得将“设备科非计划换胶囊/维修台账”直接混入正样本（包含粘胶、起皱、换规格、预防性早拆等非泄露工况）。

3. **特征与算法双轨路线**
   - **少而精、强物理相关**：聚焦与胶囊泄露强相关的曲线特征，拒绝盲目堆叠无物理解释的黑盒特征。
   - **白盒与轻量 ML 双轨对比**：构造可解释的“与/或/非”布尔逻辑规则及浅层规则树，并与轻量 ML 模型（如逻辑回归、浅层树模型）在严格防泄漏切分下同基准对比。
   - **评估双视角**：事件级（每次独立泄露事件的检出率、检出延迟轮胎条数、正常生产期误报率）+ 单胎级（PR-AUC、Recall、Precision、F-beta）。
   - **工况隔离字段使用边界**：`prev_gap_sec`、`is_post_downtime`、`cycle_duration_sec` 严禁作为普通线性/单调判别特征直接喂给模型，仅用作**上下文基线重置开关**与**停机冷启动/暖模防误报护栏**。
   - **跨周期上下文构造约束**：除单胎绝对物理特征外，需构造相对本机台前 $K$ 条历史正常胎的滑动残差（抑制跨机台传感器/阀门零点差异与慢漂移）；基线必须严格单向因果（仅使用早于当前胎的周期）、仅用未报警正常胎更新（防连续泄露污染基线）、跨长停机清空重建，窗口长度 $K$（如候选 `3, 5, 10, 20`）待多事件标签就位后实证标定。

## 2. 物理机理与关键先验发现

基于单机台 `CU412` 探索性分析（详情及图 1 至图 8 见 `reports/cu412_eda_v1/cycle_segmentation_spec.md` 与 `./figures/`）：

1. **四通道信号物理含义**
   - `PressureInBladder_Actual`：胶囊内压（bar），变化上报，约 1 s 分辨率。全量核验最低值固定为 `0.000 bar`，无负数记录（抽真空负压疑似被仪表零值截断，待产线最终确认是否有独立真空度信号）。
   - `PercentageControlValveOpenPressureInBladder_Actual`：补压**进气阀**开度（%），非排气阀。
   - `TemperatureLeakyBladder_Actual`：胶囊检漏温度（deg C），约 10 s 采样。停机开模期间可持续处于 `95~107 deg C`，绝不能直接按全时段高温报警；每次正常合模低压定型瞬间亦存在 `~90~96 deg C` 正常热浪尖峰，必须分阶段提取特征。
   - `Barcode_Actual`：轮胎条码事件流。

2. **释放阶段物理边界（排气 + 吹气脱模小鼓包 + 抽真空）**
   - 经产线老师傅确认与逐秒数据核验，中压保压（`P3B`）结束后的释放全过程包含三个连续子段：
     - `P4A_Exhaust`（排气，中位约 `33 s`）：进气阀关闭至 `0%`，内压从约 `12 bar` 衰减至 `0.000 bar`；正常周期该阶段检漏温度保持平稳（约 `52~57 deg C`）。
     - `Bump_Unload`（吹气脱模小鼓包，物理分界线）：排气归零后进气阀主动点开一次短脉冲（`10%` 或 `30%`），在压力线上形成 `~0.15~0.40 bar` 微压鼓包用于顶松熟胎卸模。**该脉冲及微压鼓包是排气阶段与抽真空阶段的 100% 必现物理分界线。**
     - `P4B_Vacuum`（抽真空，中位约 `35~37 s`）：脱模鼓包回落至 `0.000 bar` 后进入抽真空；正常周期检漏温度恰从该分界线开始急剧爬坡至 `~83~96 deg C`。若本胎后紧接长停机（无下一胎定型脉冲），采用配置兜底窗口 `37 s` 截断并标记 `vacuum_capped_by_stop = True`，以保全停机前高危末胎。

3. **2026-12-04 PLC 工艺参数变更（防混杂红线）**
   - `2026-12-04 12:38` 之后，PLC 出现两项同步变化：
     1. 条码写入由“升压过 `2.0 bar` 前约 `5.0 s` 写入”改为“先写空串 `""` 清零、再提前至过 `2.0 bar` 前约 `44.0 s` 写入”（漂移 ~`38~39 s`），故严禁按条码时间切分周期。
     2. 脱模进气脉冲幅度由 `30%` 多数切换为 `10%`，部分周期脱模压力鼓包持续时长拉长至 `20~32 s`（峰高达 `~0.38 bar`）。后续基线比较与特征检验须注意 12/04 前后分层对照。

4. **已确诊首例泄露样本（`CU412` 于 `2026-12-07 01:45`）特征画像**
   - 与同工艺 `Post-12/04` 340 条标准正常胎基线对比：
     - 压力与进气阀在全部 9 个阶段内均落于正常波动带内（`|z| <= 1.4`，排气衰减归零耗时同为 `17.0 s`），符合小孔/针眼微漏被高压 PID 补压掩盖的特征。
     - 检漏温度为决定性判别信号：`P2A` 至 `P3B` 稳态区全程偏高 `+25.3 ~ +30.2 deg C`（`z = +19.3 ~ +20.7`）且呈现锯齿波动；进入 `P4A` 排气阶段后温度于 10 s 内暴涨 `+45.0 deg C` 至全 8 天极值 `122.6 deg C`（`z = +38.8`）。
     - 紧邻前 3 条胎（`t-3, t-2, t-1`）各项指标完全正常，本例为当次破损。
   - **警示**：严禁依据单一正样本提前丢弃压力与进气阀特征；更大破口、不同机台或不同传感器位置下，三通道应采用逻辑互补组合。

## 3. 仓库现状与已验证代码资产

### 3.1 Git 与目录状态

- 远端仓库 `origin`：`https://github.com/LechenWang9527/capsuleLeakPred.git`。
- 当前本地仅存在根提交 `8b6994a`（`chore: initialize capsuleLeakPred research repository structure`），远端完全零数据、零敏感文件名。
- 以下工作区新增及修改文件**尚未提交**：
  - 核心配置与源码：`configs/segmentation.yaml`、`src/capsule_leak_pred/data/__init__.py`、`src/capsule_leak_pred/data/raw_io.py`、`src/capsule_leak_pred/data/segmentation.py`
  - 单元测试：`tests/test_segmentation_invariance.py`
  - 脚本：`scripts/plot_release_phase_zoom.py`、`scripts/plot_single_tire_phases.py`、`scripts/validate_ratio_segmentation.py`、`scripts/plot_leak_case_comparison.py`
  - 文档与分析图表：`reports/cu412_eda_v1/cycle_segmentation_spec.md` 及 `./figures/` 下 `fig1` 至 `fig8`
  - 根目录未跟踪临时文件：`link.txt`（请先向用户确认用途，不要误提交）
- 本地 `data/interim/` 已生成并受 `.gitignore` 屏蔽的文件：`cu412_release_phase_summary.json`、`cu412_single_tire_phases_demo.json`、`cu412_ratio_segmentation_audit.json`、`cu412_leak_vs_normal_diff.json`、`raw_inventory_audit.json`。

### 3.2 已实现模块与接口核验

1. **`configs/segmentation.yaml` + `src/capsule_leak_pred/data/segmentation.py`**
   - 实现了完全无硬编码绝对 Y 值的单胎自适应相对比例 9 阶段动态切分引擎（`P0_Shaping`, `P1_Pressurize`, `P2A_HighP_Cool`, `P2B_HighP_Steady`, `P3A_RampDown`, `P3B_MidP_Hold`, `P4A_Exhaust`, `Bump_Unload`, `P4B_Vacuum`）。
   - 核心导出符号（见 `src/capsule_leak_pred/data/__init__.py`）：`load_segmentation_config`, `detect_complete_cycles`, `build_dynamic_grid`, `zoh_resample_single`, `segment_cycle_phases`, `CompleteCycle`, `PhaseSegment`, `CycleSegmentationResult`, `PHASE_METADATA`。
   - 实测性能：在 `12/01~12/09` `CU412` 全部 665 条完整胎上切分通过率 **`665 / 665 (100.00%)`**（含 10 条 `709~756 s` 暖模长周期、16 条停机前周期）；真胎 `0.65x / 1.40x` 压力缩放边界偏差 `0.0 s`。

2. **`src/capsule_leak_pred/data/raw_io.py`**
   - 提供 `load_raw_channels`（流式 `zipfile` + `iterparse` 只读解析，支持 `MM/DD/YYYY HH:MM:SS:fff` 冒号毫秒时间戳与 `QualityState == Good` 过滤）。
   - **已知局限（GPT 接手后优先扩展）**：当前 `load_raw_channels` 仅使用 `raw_path.glob("*.xlsx")` 非递归扫描，未隔离损坏文件，且返回结构未按 `Workcenter` 分组；扩展到 11 月全量及多机台时需升级。

3. **自动化单元测试（`tests/test_segmentation_invariance.py`）**
   - 包含 4 个测试：`test_pressure_scale_invariance`（压力 `0.65x / 1.40x`、脱模阀 `0.30x` 缩放边界误差 `<= 1.0 s`）、`test_severe_leak_zero_unload_bump`、`test_pre_downtime_vacuum_fallback`、`test_warmup_long_cycle_755s`。
   - 当前状态下 `python -m unittest discover -s tests -v` 实测 **4/4 全部通过**。

4. **旧探索脚本说明**
   - `scripts/plot_release_phase_zoom.py` 与 `scripts/plot_single_tire_phases.py` 属于前期探索脚本，内部仍含早期示例阈值；后续所有正式管线均须统一调用 `src/capsule_leak_pred/data/segmentation.py` + `configs/segmentation.yaml`。

## 4. 本地原始数据与标签盘点（2026-12-10 最新批次）

所有原始文件均保留于 `data/raw/`（`.gitignore` 已屏蔽），详细机器可读盘点结果保存在 `data/interim/raw_inventory_audit.json`（含每个文件的校验前 12 位、时间起止、行数与工作中心）。

### 4.1 传感器曲线数据现状（仅覆盖 `CU412`）

- 合并原有 4 个表与 `data/raw/batch_20261210/` 中新增 17 个曲线表，共 **21 个时序 `.xlsx` 文件**，全部属于机台 `CU412`，且全部仅包含 4 个标准通道（无独立负压/真空度新通道）：
  - **20 个完好文件**，按 4 个通道分别覆盖 5 个连续导出时段（`2026-11-01 00:00` 至 `2026-12-09 15:54`），累计共 **`3,505` 个唯一有效数字条码**。
  - **1 个损坏文件**：`data/raw/batch_20261210/` 中存在 1 个约 `1.24 MB` 的压力表因导出/拷贝未完整触发 `BadZipFile`；同目录下已有其 `12.34 MB` 完整重下版（带 `(1)` 后缀，覆盖 `2026-11-18 00:32 ~ 2026-11-25 23:59`），故该时段无实质数据丢失，只需将该损坏文件隔离或跳过。
- **已知数据断档**：
  1. `2026-11-09` 全天 24 小时：4 个通道全部缺失（批 1 止于 `11-08 23:59`，批 2 始于 `11-10 00:00`）。
  2. `2026-12-01 00:00 ~ 15:53`（约 16 小时）：4 个通道全部缺失。
  3. `2026-11-16 06:40 ~ 2026-11-18 00:32`：检漏温度持续有采样，但压力、阀位、条码在此期间无新周期，疑似长时间停机。

### 4.2 标签表（位于 `data/raw/batch_20261210/`）盘点与正样本瓶颈

- 全表共 **`294` 条 `Anom.c. = 60` 记录**（`Curing Time` 范围 `2026-09-20` 至 `2026-12-10`，主体集中于 `2026-11-01 ~ 12-10`），覆盖全厂 **`114` 台硫化机**：
  - `X/`（确诊报废）：`265` 条
  - `O/`（封存复检合格放行）：`22` 条
  - `S/`（封存待复检）：`5` 条
  - `R/`（返修）：`2` 条
- **核心瓶颈发现**：
  - 将 `FC60` 与现有 `CU412` 3,505 条条码全量交叉比对后，确认 **`CU412` 在整整 40 天内仅有 `1` 条 `FC60` 记录**（即已精查的 `2026-12-07 01:45` `X/`）；整个 11 月份 `CU412` 无任何 `FC60` 记录。
  - 单台机台难以提供足够独立泄露事件，必须跨机台补充高频泄露机台曲线。

### 4.3 已锁定的 Top 7 高发泄露机台（用户明确聚焦目标）

按 `FC60` 中纯 `X/` 确诊报废数量与独立破损事件数（按 6 小时聚类），建议优先补导以下 7 台机台（共含 **`59` 条 `X/`、`36` 次独立破损事件、`8` 条 `O/` 困难负样本**）：

| 机台 (`Cav.`) | `X/` 报废数 | 独立事件数 | `O/` 放行数 | 关键出事日期分布（`Curing Time`） |
|---|---:|---:|---:|---|
| `CU119` | 9 | 6 | 2 | `11-07(x1), 11-14(x4), 11-20(x1), 11-23(x1), 11-25(x1), 11-29(x1)` |
| `CU109` | 8 | 8 | 0 | `11-08, 11-12, 11-27, 11-29, 12-01, 12-03, 12-06, 12-08` |
| `CU308` | 8 | 8 | 0 | `11-09, 11-11, 11-14, 11-16, 11-19, 11-28, 12-01, 12-07` |
| `CUG02` | 13 | 1 | 0 | `11-10 10:09` 单次连环报废 13 条 |
| `CU307` | 7 | 5 | 2 | `11-03(x1), 11-07(x2), 11-11(x1), 11-15(x2), 11-29(x1)` |
| `CU410` | 6 | 6 | 3 | `11-11, 11-16, 11-28, 11-30, 12-02, 12-03` |
| `CU814` | 8 | 2 | 1 | `11-07(x3), 11-24(x5)` |

## 5. 本地运行环境与工具约束

- Python 解释器：`Python 3.12.10`（`E:\apps\Python\python.exe`）。
- 已安装关键包：`numpy 2.5.5`, `pandas 3.1.1`, `pyarrow 26.0.1`, `pymupdf 2.2`, `PyYAML 6.0.4`。
- **未安装关键包**：`matplotlib`, `seaborn`, `openpyxl`, `scipy`, `scikit-learn`。
  - 当前 `.xlsx` 解析统一使用标准库 `zipfile` + `xml.etree.ElementTree.iterparse`。
  - 当前出版级绘图统一采用拼装 SVG 字符串 + `pymupdf` 栅格化输出 PNG。
  - 若后续建模阶段需要 `scikit-learn` / `lightgbm` / `scipy`，安装后须按 `AGENTS.md` 第 4.2 条生成并锁定 `pyproject.toml` 或 `requirements.txt`。

## 6. 建议 GPT 接手后的分步执行路线

### Step 1: 本地原始目录整理与 Top 7 最小补导清单（征得用户确认后执行）

1. 按 `AGENTS.md` 规范且征得用户确认后，整理 `data/raw/`（保留文件只读内容不变，仅规范归档）：
   - 将标签表移入 `data/raw/labels/`；
   - 将 20 个完好 `CU412` 曲线表归入 `data/raw/timeseries/CU412/`；
   - 将 `1.24 MB` 损坏文件隔离至 `data/raw/_corrupt_quarantine/`，防止批量解析脚本报错；
   - 重新生成本机 `data/raw/CHECKSUMS.sha256`（继续保持本地忽略，严禁推至远端）。
2. 从 `FC60` 中为上述 Top 7 机台导出精确的“事件前后各 1~2 天最小补导时间窗口表”（含对应 `O/` 复检放行胎时段），协助用户低成本导出多机台数据。

### Step 2: 升级 `raw_io.py` 并全量审计现有 `CU412` 3,505 条周期

1. 改造 `src/capsule_leak_pred/data/raw_io.py`：
   - 支持递归扫描或按机台目录分组加载（返回 `Dict[Workcenter, Dict[Tag, DataFrame]]`）；
   - 自动跳过已隔离目录及异常损坏压缩包并输出 `logging` 警告，且严谨支持同机台多时段文件合并与跨文件边界连续性；
   - 保持对仅传入单目录的向后兼容，确保 `tests/test_segmentation_invariance.py` 与现有脚本不破坏（或同步更新调用方）。
2. 在现有 `CU412` 全部 20 个完好文件（`11/01~12/09` 约 `3,505` 条周期）上跑通 `segmentation.py`，重点审计：
   - 11 月全月 9 阶段动态切分通过率与失败边界案例；
   - 11 月存在的多处检漏温度 `>= 105 deg C` 时段（如 `11-01`, `11-15`, `11-27~28`）究竟属停机高温还是活跃压胎高温——该审计可直接检验并完善正常胎防误报机制（`CU412` 11 月无 `FC60` 报废）。

### Step 3: 构建单胎 9 阶段特征提取器与结构化宽表管线（`features/`）

1. 在 `src/capsule_leak_pred/features/` 与 `configs/features.yaml` 中实现单胎结构化特征构建器，产物输出至 `data/processed/`（`.parquet` 或 `.csv`）：
   - **主键与工况控制列**：`workcenter`, `barcode`, `t_cure_start`, `t_cure_end`, `cycle_duration_sec`, `prev_gap_sec`, `is_post_downtime`, `has_next_tire`, `vacuum_capped_by_stop`, `p_high`, `p_mid_ratio`, `v_shape`。
   - **核心物理特征（围绕强相关通道与阶段）**：
     - 稳态区（`P2A / P2B / P3A / P3B`）：检漏温度均值/P90/升温斜率/锯齿波动度（一阶差分绝对值均值），进气阀稳态开度均值/P90/积分，压力相对 `p_high` 压降与波动度；
     - 释放阶段（`P4A / Bump / P4B`）：`P4A` 排气温升（`temp_end - temp_start`）、排气温度峰值/均值、排气压力衰减至零耗时、`Bump` 脱模鼓包峰值/持续时间/温升、`P4B` 抽真空段起点温度/终点温度/升温斜率；
     - 跨通道耦合特征：稳态进气阀做功与压降耦合项，停机前/冷态标识保护位。
   - **防泄漏上下文差分特征**：同一机台按时间排序、跨长停机清空、仅用未报警历史正常胎队列更新滑动基线（同时保留绝对值与相对前 $K$ 条正常基线差值）。

### Step 4: 接入 Top 7 机台数据、标签关联与多事件物理规律分析

1. 用户补导 Top 7 机台曲线后，跑通全机台切分与特征大表构建，按 `(Workcenter, Barcode)` 精确关联 `FC60`（需专门检查：若某次 `X/` 出现前 3 条中有未打 `O/` 的漏标早期微漏胎，须绘制类似 `Figure 8` 的连续事件前序多胎轨迹图与用户核对，避免标签噪声污染）。
2. 系统对比多机台、多破损事件下“温度主导型 vs 压力/阀位主导型 vs 释放段异常型”特征分离度，评估跨机台基线差异，并实验标定上下文窗口 $K$。

### Step 5: 防泄漏验证切分、白盒逻辑规则 vs 轻量模型双轨对比与 Git 同步

1. 在 `src/capsule_leak_pred/evaluation/` 与 `src/capsule_leak_pred/models/` 实现严格防泄漏评估框架：
   - 切分边界：按**独立泄露事件时间顺序 + 留机台分组（Leave-One/Group-Machine-Out）**验证，严禁随机打散同机台或同一连环事件的相邻轮胎；
   - 双视角指标：事件级（事件检出率、首胎检出延迟、正常胎误报率）与单胎级（PR-AUC、Recall、Precision、F-beta）；
   - 双轨模型：可解释布尔组合规则（“与/或/非”表达式及浅层规则树）对比轻量 ML 模型（如 Logistic Regression / 浅层树模型），并单独报告停机冷启动子集误报率；
   - 全流程实验结果、配置快照与 Git commit hash 归档至 `experiments/`，出版级图表输出至 `reports/figures/`。
2. **Git 清理与远端同步提醒**：
   - 在与用户确认工作区根目录 `link.txt` 处置，并确保所有待提交图表/文档均不含真实业务条码长串（注意检查 `reports/cu412_eda_v1/figures/cu412_eda_v1_fig2_*` 与 `fig3_*` 图中是否含条码，若含则决定不提交或脱敏重绘）及任何原始/中间数据后，按 `AGENTS.md` 第 5 节规范分阶段 `git commit` 并 `git push origin main`。
