# 胶囊泄漏预警 · 项目台账

**第四阶段 · 跨机预测 · 正式封存主线已升级为 `T02_MAINLINE_B4_Combo_AB_v2`（2026-12-31，哈基米直聊独立交付，封存清单 `experiments/t02_fleet_learning/results/b07_full_cycle_fpam/MAINLINE_FREEZE_v2.json`，10/10 核心资产 SHA-256 锁定，旧 `MAINLINE_FREEZE_v1.json` 只读保留作历史见证）！** 新主线在原冻结通用底座（10s 12 机 `c1.model` + `U2c` 在线双尺度滚动共形 + `Engine 1 v2`）上叠加两项已通过 10/10 对抗单测与 6/6 主线回归测试的因果升级——**模块 A（停机 `>=15m` 后 `k<=10` 胎 `1.6x` 阈值边际）**与**模块 B v2（硫化中段重尾爬升 + 零新增超参热态超温门控 `T_sm(t) > max(hi_q99, plat_med + 2.0C)`）**——经全厂一期 **30 机 / 71,136 正常胎** 盲锁回归验证全面优于旧主线 `R02_Online_U2c`：
- **全厂 30 机总账**：召回零退化（首胎 `52/60 = 86.7%`、事件 `57/60 = 95.0%`、逐胎 `74/97 = 76.3%`），合计误报由 `161 (2.26‰)` 直降 **`-19.3%`** 至 **`130 (1.83‰)`**，最差单机由 `CUH12 (8.45‰)` 压至 **`CUB06 (5.78‰)`**，**`< 5.0‰` 达标机数由 `26/30` 跃升至 `29/30 (96.7%)`**，并新增 5 起真实中段破囊/爆囊提前 `83–614s` 拦截（含 `CUH12-1179` 前驱爆囊胎提前 614s）。
- **16 台 1s B–H 字母机总账（32,691 正常胎，19 起确认非沙眼 / 33 胎）**：首胎 `16/19 (84.2%)`、事件 `18/19 (94.7%)`、逐胎 `24/33 (72.7%)`，误报由 `2.69‰ (88)` 降至 **`1.99‰ (65)`**（扣真爆囊前驱 `CUH12-1179` 为纯正常 **`1.96‰ (64)`**，模块 B 自身在 32,697 条真正常胎上 `0` 误报），`< 5‰` 由 `13/16` 升至 **`15/16`**；11 台带原厂 FAW 通道直面对比中首胎 **`83.3% vs 72.2%`**、逐胎 **`71.9% vs 50.0%`**、最差单机误报 **`5.78‰ vs 7.23‰`** 全面压制原厂。
- **14 台 10s 老区零退化**：老 12 台数字机首胎 `31/36`、误报 `1.94‰ -> 1.77‰` 且 **`12/12` 全员 `< 5‰`**（`CU421 6.96‰ -> 4.75‰`）；A 排 2 台首胎 `5/5`、误报 `1.38‰ -> 0.69‰`。`T03` 沙眼 `B01` 已封盘待进 `B02`。

[非沙眼测试接续](docs/plans/T02-fleet-cross-machine-leak-pred/active/B01-B02-12m-lomo-foundation/REPORT.md#case-replay) · [沙眼专项 T03](docs/plans/T03-pinhole-leak/REPORT.md) · [T03-B01 摸底报告](docs/plans/T03-pinhole-leak/active/B01-local-multichannel-observability/REPORT.md) · [沙眼上轮结果](experiments/pinhole_conditional_v3/results.md) · [交接记录](#交接记录) · [总规划](docs/PROJECT_ROADMAP.md#stages) · [名称与旧编号](docs/PROJECT_ROADMAP.md#naming) · [各轮进展](docs/plans/T02-fleet-cross-machine-leak-pred/REPORT.md#rounds) · [方案比较](docs/plans/T02-fleet-cross-machine-leak-pred/REPORT.md#comparison)

## 从这里继续

### 1. 目前选哪个方案

优先检出每起非沙眼泄漏的第一条胎。首胎检出相同时比较误报，要求每台机不超过 5‰。主线候选仍按 35,529 条可评分正常参考胎比较。冻结前段降温筛查迁移到原 12 机后首胎未增加，且两台机超过 5‰，已停止采用。

| 方案 | 首胎检出 | 误报次数 | 合计误报率 | 最差机台 | 事件检出 | 用途 |
|---|---:|---:|---:|---:|---:|---|
| **15 特征精简版（C1）** | **30/36** | **15** | **0.422‰** | **2.97‰** | 33/36 | 首胎和误报优先的开发候选 |
| 64 特征温度形态版（B2） | 30/36 | 18 | 0.507‰ | 3.24‰ | 34/36 | 在 CU107 多补报 1 起的对照 |
| 原跨机基线（F1） | 30/36 | 29 | 0.816‰ | 4.59‰ | 34/36 | 第 2 轮历史基线 |
| 冻结前段加排气（R04-F） | 30/36 | 87 | 2.448‰ | 8.19‰ | 34/36 | 原 12 机迁移失败，不进入主线 |

首胎命中仍为 83.3%。精简版比原跨机基线少 14 次误报，但少补报 1 起。R04-F 保留全部原有首胎，却没有补回 6 条漏检首胎，误报增加 72 次，CU914 和 CU512 分别达到 8.19‰ 和 5.87‰。冻结单机基准 H0 保留，开发候选尚未通过独立新机盲测。

### 2. 做到哪一步

| 进度 | 工作 | 结果 |
|---|---|---|
| 已完成 | 第 1 轮 · 方法初筛 | 从跨机树模型、线性模型和卷积特征中筛选方法 |
| 已完成 | 第 2 轮 · 控制误报 | 原跨机基线的 12 台机误报率均在 5‰ 以内 |
| 已完成 | 第 3 轮 · 特征复验 | 修正压力历史与训练负例。排气与精简组共 10 个方案、120 条逐机结果。旧排名已撤回 |
| 已完成 | [第 4 轮 · 首胎补检](docs/plans/T02-fleet-cross-machine-leak-pred/active/B01-B02-12m-lomo-foundation/REPORT.md#first-tire) | 同压阀位、首胎专训各补回 0/6，误报总数分别为 90 和 75。两种方案均停用 |
| 已完成 | [第 5 轮 · 四台新机案例测试](docs/plans/T02-fleet-cross-machine-leak-pred/active/B01-B02-12m-lomo-foundation/REPORT.md#case-replay) | CU321 使用原检漏温度首胎早报 1 秒。CUG07、CUF02、CUC02 使用胶囊内 PT100 单列回放，R03 同批首胎 3/3，不能替代独立验证 |
| **当前** | [T02-B03 · 第 4 轮原 12 机迁移](docs/plans/T02-fleet-cross-machine-leak-pred/active/B03-first-tire-cooling/T02_B03_REPORT.md#r04) | 固定 R03 规则回放原 12 机，首胎仍 30/36，误报 87/35,539，CU914 与 CU512 超过 5‰。保留 C1 主线，停止直接迁移 |

当前交接点为 `T02-B03-R04`。12 机验证使用原检漏实际温度，三台 PT100 使用胶囊内温度，测点不同，结果分开保存。下一步只在新连续时段用固定版本验证三台 PT100，不能按本批三条已知案例调参。

### 3. 还有什么没解决

- **首胎漏检** 原 12 机仍有 6 起未补回，R04 只新增 1 起后胎报警，首胎仍为 30/36。三台 PT100 的 R03 同批首胎 3/3 仍需同通道独立时段。
- **误报代价** R04-F 误报 87/35,539，CU914 为 8.19‰，CU512 为 5.87‰，停止采用。新增误报主要集中在 11 月 28 日两段低起温连报，现场原因待查，不得用门槛事后修补。
- **验证缺口** T02-B03 专项 33/33 通过，R04 原 12 机回放的 12 折 C1 复现、输入键核对和逐胎评估均完成。三台 PT100 尚无独立连续时段，扩充机台与封存仍未启动。
- **待决事项** [扩充机台与封存](docs/plans/T02-fleet-cross-machine-leak-pred/PLAN.md)还未批准。CU410 继续封存，CU412 保持隔离。

更新于 2026-12-30 UTC+8，分支 `main`，基准提交 `8e87f94`。R04 代码、结果及交接更新在本地工作区，尚未提交。总规划 1.43，沿用交接 01。

## 全项目分层总台账

### 一、大任务与专项总览

| 编号与名称 | 所属阶段 / 目录 | 当前状态 | 负责人与写区 | 核心里程碑 / 关键实测 | 入口 |
|---|---|---|---|---|---|
| **历史底座（阶段 1-3 + 早期阶段 4）** | `docs/archive/` | 已归档结项 | 只读归档 | 冻结 `H0`（老三机首胎 `19/20`、误报 `3/7,642`）；验证 `SegB` 压力动态排气定位；完成 V1-V5 方法沉淀 | [归档索引](docs/archive/INDEX.md) |
| **沙眼预测（T03）** | 第四至第六阶段 · `docs/plans/T03-pinhole-leak/` | **`T03-B01`（`R01+R02`）已正式封盘结项；当前主推启动 `T03-B02` 现场 PLC 探针与扩池** | Antigravity 直聊（哈基米）独立负责（写区：`docs/plans/T03-pinhole-leak/`、`experiments/t03_pinhole_leak/`、`data/interim/t03_pinhole/`、`reports/figures/t03/`） | `T03-B01` 完成 R01 摸底与 R02 封盘精修（10/10 单测全绿、零标签先锁后评）：确立 **`M1` 去漂移单向排气波形（`DetrExh_Peak/RMS`）+ `M3` 分工况尾部校准**（稳降误报 `36%–56%`），严苛 `7/7 <= 5‰` 下首胎翻倍（`2/10`）、逐胎翻 5 倍（`5/39`），`4.08‰` 档首胎 `3/10`、事件 `4/10`、逐胎 `7/39`，并首次在 `CUB17 4.63‰` 下首胎命中 `CUB17_0805`；同时淘汰 `DM_TempAvg`、`DetrExh_FPCA` 与双层嵌套 `Tippett/TruncFisher`，锁死其余 5–6 起旧曲线零信号上限，正式转入 `T03-B02` 现场探针（新增 `PT100T/EST/ADTT`） | [T03 总报告](docs/plans/T03-pinhole-leak/REPORT.md) · [B01 封盘报告](docs/plans/T03-pinhole-leak/active/B01-local-multichannel-observability/REPORT.md) · [R01 vs R02 热图](reports/figures/t03/b01_r02/b01_r02_vs_r01_first_tire.png) |
| **单机预测（T01）** | 总规划第四阶段 · `docs/plans/T01-non-pinhole-leak/` | **阶段暂缓/留作无监督对照（`B05` 首轮已收口）** | Antigravity 直聊（哈基米）维护 | 冻结 `H0` 保留；`B03-R2` 8 机达标；`B04` 暴露 10s 刷新短板；`B05` Gate 1 刷新 8 机最佳（`<= 0.70‰`）且 `CU107` 达 `7/8`，因 `CU215` 反弹止步并沉淀 M0/M2/M4 底座供 `T02` 复用 | [T01 计划](docs/plans/T01-non-pinhole-leak/PLAN.md) · [T01 报告](docs/plans/T01-non-pinhole-leak/REPORT.md) |
| **跨机预测（T02）** | 第四阶段 · 模型与特征筛选 | **`T02-B04`（`R01+R02`）已完成封盘；待现场回传快探针数据启动 `T02-B05`** | Antigravity 直聊（哈基米）已接管（交接序号 02；新写区：`B04-high-recall-10pm-frontier/`、`experiments/t02_fleet_learning/b04_high_recall_10pm/`；历史 `B01–B03` 只读保留） | `T02-B04-R02` 推出 `R02_Online_Main`（13/13 单测、15/15 SHA-256 盲锁）：首次突破 `30/36` 达**首胎 `31/36 (86.1%)`、事件 `34/36 (94.4%)`、逐胎 `45/59`、误报 `1.94‰`（`12/12 < 10‰`）**，3 台 `PT100` 首胎 `3/3` 且全 `<= 3.84‰`；穷尽证实余下 5 条首胎系本地 4 通道物理盲区 | [T02 计划](docs/plans/T02-fleet-cross-machine-leak-pred/PLAN.md) · [T02-B04 结项报告](docs/plans/T02-fleet-cross-machine-leak-pred/active/B04-high-recall-10pm-frontier/T02_B04_REPORT.md) · [快导提示词](docs/plans/T02-fleet-cross-machine-leak-pred/active/B04-high-recall-10pm-frontier/快速导出提示词_20261230.txt) |
| **`V01` VentPulse 管口出水视频曲线** | 独立子项目 · `water_discharge_video/` | **阶段 3B 闭环，待进阶段 4** | Antigravity 直聊（哈基米）独立维护 | `B01-B04` 独审初审+增量复核+12/12 单测全过，纯视觉高可信覆盖 `80.42%`，生产极简曲线已出 | [V01 状态](water_discharge_video/PROJECT_STATE.md) |

### 二、单机预测（T01）历史对照

| 子任务 | 主题与目标 | 状态 | 样本边界 | 核心已核实结果 | 未决项 / 留存教训 | 计划与报告 |
|---|---|---|---|---|---|---|
| 现场取数（T01-B01） | 现场标签收件（FC60/NCM354）与连续曲线取数对齐 | **阶段收口**（2026-12-25） | `CU914/CU920` 40 天 + 三案例切片 + 全厂 12 月 FC60 | 5,255 条 NCM354 匹配 102（歧义 0、超界 0）；`CU914/CU920` 6/6 曲线切片校验通过 | 12/05 零记录待排产台账核实 | [PLAN](docs/plans/T01-non-pinhole-leak/active/B01-field-data-intake/PLAN.md) · [REPORT](docs/plans/T01-non-pinhole-leak/active/B01-field-data-intake/REPORT.md) |
| 双机基准复现（T01-B02） | `CU914/CU920` 冻结 `H0` 复现与 L1-L5 五层归因 | **已完成**（2026-12-25） | `CU914`（2,922 正常 + 1 起 5 胎）、`CU920`（1,883 正常） | `CU914` 误报 `4.45‰` 且真漏 `5/5` 全中（原厂 `112.17‰`）；`CU920` `0.00‰`（原厂 `26.91‰`）；5 次换方 0 误报 | 证实原厂阈值过敏是主因；暴露 800s 排气窗顶截断 | [PLAN](docs/plans/T01-non-pinhole-leak/active/B02-cu914-cu920-h0-replay/PLAN.md) · [REPORT](docs/plans/T01-non-pinhole-leak/active/B02-cu914-cu920-h0-replay/REPORT.md) |
| 配方分组（T01-B03，含第 2 轮） | 8 台开发机 `Recipe ID` 分桶 + 漂移影子换血 + 物理守卫消融 | **开发集已完成**（2026-12-27） | 老三机 `CU109/119/308` + 新五多配方机 `CU914/920/214/421/511` | `R2_S4b_DriftShadow_RF2p5C` 老三机 `1/1/0` 反超 H0；新五机误报 `273 -> 10` 全 `<= 1.06‰`；事件 `27/27`、首胎 `24/27`、逐胎 `34/40`；9/9 单测 + 4/4 压测通过 | 延迟重训存在 `qc_cutoff < 15` 影子窗与标定窗重叠缺陷（已在 B05 M0 修复） | [PLAN_V2](docs/plans/T01-non-pinhole-leak/active/B03-recipe-id-utilization/PLAN_V2.md) · [REPORT_V2](docs/plans/T01-non-pinhole-leak/active/B03-recipe-id-utilization/REPORT_V2.md) |
| 独立机台复验（T01-B04） | 冻结 `H0` 与 `B03-R2` 独立机台离线复验（首批 + 第二批） | **复验未通过，停止晋级**（2026-12-29） | 首批 `CU512/CU809`（5,406 正常，0 非沙眼）；第二批 `CU215/CU107`（8,076 共同正常，9 起 19 胎下胎肩裂口） | 首批 `0/5,406` 误报但无非沙眼样本；第二批共同误报 `51 -> 14`（`CU215 3.51‰`, `CU107 0.23‰`），但首胎 `6/9 -> 5/9`、逐胎 `5/19`、原厂漏报 4 起全漏、`CU215` 4 连误报 | 19 胎精确归因：`5` 命中 + `2` 被 20s 护栏误杀 + `4` 30s 后冒头被截断 + `1` 跨配方共享方差蒙蔽 + `7` 单传感器物理盲区；`CU215` 连报系 10s 相位混叠 | [PLAN](docs/plans/T01-non-pinhole-leak/active/B04-independent-blind-test/PLAN.md) · [REPORT](docs/plans/T01-non-pinhole-leak/active/B04-independent-blind-test/REPORT.md) |
| 自适应窗口（T01-B05） | 面向 10 秒低频刷新与跨机台热型的自适应窗口、局域分桶与相位容差升级（首轮） | **部分有效，触发停止条件并收口**（2026-12-29） | Gate 1：8 台开发机；Gate 2：冻结零调参回放 `B04` 4 机反例 | Gate 1 全过：老三机 `0/1/0`、新五机 `5` 误报（最差 `0.70‰`）、9/9 单测 + 4/4 压测全绿、M5 证伪淘汰；Gate 2：`CU512/CU809 0.00‰`，`CU107 0.46‰` 且检出跃升至 **`4/4` 事件 / `3/4` 首胎 / `7/8` 胎**，`CU215` `09-10` 4 连误报消除但总误报反弹至 `9.45‰` | 精准查明 `CU215` 反弹根因：M1 未把 `[21,29s]` 护栏绑定到安静地平线（误放早回温悬崖）+ M3 未毕业冷启动过早介入；M0/M2/M4 成果复用于 `T02` | [PLAN](docs/plans/T01-non-pinhole-leak/active/B05-cadence-aware-adaptive-window/PLAN.md) · [REPORT](docs/plans/T01-non-pinhole-leak/active/B05-cadence-aware-adaptive-window/REPORT.md) |

### 三、跨机预测（T02）任务进度

| 任务 | 状态 | 已完成或需要交付 | 编号与证据 |
|---|---|---|---|
| 数据准备 | 已完成 | 12 机 43,118 周期，341,357 个检查点。36 起非沙眼事件，59 条泄漏胎 | [T02-B01](docs/plans/T02-fleet-cross-machine-leak-pred/active/B01-B02-12m-lomo-foundation/REPORT.md#data) |
| 12 机开发与四机案例 | 已完成 | 5‰ 基线 `C1` 首胎 `30/36`、误报 `15/35,529 (0.422‰)`；三台 PT100 案例单列 | [T02-B02 各轮记录](docs/plans/T02-fleet-cross-machine-leak-pred/REPORT.md#rounds) |
| 单机正常降温与首胎补检 | R01–R04 已完成 | R03 三台 PT100 首胎 `3/3`；R04 直接迁移原 12 机未过（误报 87，两机超 5‰） | [T02-B03 R04](docs/plans/T02-fleet-cross-machine-leak-pred/active/B03-first-tire-cooling/T02_B03_REPORT.md#r04) |
| **10‰ 预算 12 机高敏算法极限攻坚** | **已完成封盘（2026-12-30，`R01+R02`）** | 13/13 单测、15/15 SHA-256 锁盘；`R02_Online_Main` 破冰首胎 **`31/36 (86.1%)`**、事件 `34/36 (94.4%)`、误报 `1.94‰`（`12/12 < 10‰`），`PT100` 保 `3/3` 且全 `<= 3.84‰`；证实余下 5 起为本地 4 通道物理盲区 | [T02-B04 报告](docs/plans/T02-fleet-cross-machine-leak-pred/active/B04-high-recall-10pm-frontier/T02_B04_REPORT.md) · [对比图](reports/figures/t02/b04/fig1_b04_r01_ablation_and_ceiling.png) |
| **全 PLC 点位探针与多通道探索** | **首轮探针与分期核实完成（2026-12-30~31）** | 4 机 490 点目录 + 13 新点 796 万行 + 17 台字母机采样率普查完成：钉死全厂三代硬件分界（一代数字+A 排 10s `LeakyBladder`、二代 B–H 排 1s 60C `PT100InBladder`、三代 I+ 排 1s 200C 内温+`PT100T` 外测漏） | [T02-B05 探针报告](docs/plans/T02-fleet-cross-machine-leak-pred/active/B05-plc-probe-multichannel-discovery/T02_B05_PROBE_REPORT.md) |
| **全机型统一抗漂移通用校准与 30 机普适性验证** | **已完成封盘（2026-12-31，`R01+R02+R03`）** | 6/6 因果与反屏蔽单测通过、30 机 SHA-256 盲锁；冻结唯一通用引擎 **`R02_Online_U2c`**：**16 台 1s B–H 字母机非沙眼首胎 `16/19 (84.2%)`（物理有信号 `16/16=100%`）、事件 `18/19 (94.7%)`、逐胎 `24/33 (72.7%)` 全面领先原厂 `14/19 · 17/19 · 17/33`，误报 `2.66‰`（16/16 `< 8.5‰`）**；14 台 10s 老区零退化，**全厂一期 30 机 / 71,138 胎全员 `< 8.5‰`（合计 `2.25‰`）**；R03 盲态闸门自动拦截 E 排两台无温/离线机 | [T02-B06 结项报告](docs/plans/T02-fleet-cross-machine-leak-pred/active/B06-universal-drift-resilient-calibration/T02_B06_REPORT.md) · [30机总览图](reports/figures/t02/b06/fig2_b06_r03_30m_generalization.png) |
| **基于封存主线的全周期极简防漏与停机稳态升级（`T02-B07`）** | **`R00 + R01 + R01b + R01-R2` 全部完成（2026-12-31，10/10 对抗单测 + 6/6 主线回归全绿、16 台 B–H SHA-256 盲锁），产出新最优候选 `B4_Combo_AB_v2`** | 主线 `R02_Online_U2c` 封存完好（8/8 SHA-256 核验通过）；16 台 B–H 实测：**模块 A（停机 10 胎放宽）**将误报由 `2.69‰ -> 1.96‰`、`15/16 < 5‰`、最差 `CUB06 (5.78‰)`；**模块 C 证伪淘汰**；**`R01-R2` 零新增超参热态超温门控（模块 B v2）**将模块 B 独立误报由 `35 (1.07‰)` 压至 `1 (0.03‰)`（且唯一 1 条系 `+73C` 真爆囊前驱 `CUH12-1179`，**32,697 条真正正常胎零误报 `0.00‰`**，全部 `7/7` 触发均为真破囊，含 `CUG04-1412` 提前 91s、`CUH12-1179` 提前 614s 拦截；同步查明 `CUD20-1282` 系低于正常平台的冷坑回弹非蒸汽爬升）；最终 **`B4_Combo_AB_v2`** 16 台 `1.99‰`（纯正常 `1.96‰`）、11 台带 FAW 通道直面 PK 首胎 `83.3% vs 72.2%`、逐胎 `71.9% vs 50.0%`、最差单机 `5.78‰ vs 7.23‰` 全面压制原厂；`R01b` 16 折 LOMO 实证现阶段须保留 10s 冻结 `c1.model` 底座待 1s 扩池后再独立训练 | [T02-B07 报告](docs/plans/T02-fleet-cross-machine-leak-pred/active/B07-full-cycle-regime-aware-architecture/T02_B07_REPORT.md) · [计划 v1.2](docs/plans/T02-fleet-cross-machine-leak-pred/active/B07-full-cycle-regime-aware-architecture/T02_B07_PLAN.md) · [R00 报告](docs/plans/T02-fleet-cross-machine-leak-pred/active/B07-full-cycle-regime-aware-architecture/T02_B07_R00_PROBE_REPORT.md) |
| 多通道三引擎扩池训练与选型 | 未启动（原 B07 顺延为 B08） | 含三代 I+ 排 `PT100T` 接入与大池复验，冻结最终版 | [T02-B08](docs/plans/T02-fleet-cross-machine-leak-pred/METHODOLOGY.md) |
| 新机盲测、边缘提频与上线建议 | 未启动（原 B08 顺延为 B09） | 封存机 `CU410` 一次性盲测与全厂落地建议 | [T02-B09](docs/plans/T02-fleet-cross-machine-leak-pred/PLAN.md) |

### 四、沙眼预测（T03）任务进度

| 任务 | 状态 | 已完成或需要交付 | 编号与证据 |
|---|---|---|---|
| **本地 7 机全通道无监督摸底与封盘精修（`R01+R02`）** | **正式封盘结项（2026-12-30）** | 10/10 因果单测全绿；R02 确立 `DetrExh_Peak/RMS + RegimeNormM3`（`7/7 <= 5‰` 下首胎 `2/10`、事件 `3/10`、逐胎 `5/39`；`4.08‰` 档首胎 `3/10`、事件 `4/10`、逐胎 `7/39`；`CUB17 4.63‰` 首破 `CUB17_0805`），证伪淘汰 `DM_TempAvg`、`DetrExh_FPCA` 与双层 `Tippett/TruncFisher`，锁死旧曲线上限 | [B01 封盘报告](docs/plans/T03-pinhole-leak/active/B01-local-multichannel-observability/REPORT.md) · [R01 vs R02 热图](reports/figures/t03/b01_r02/b01_r02_vs_r01_first_tire.png) |
| **现场未导出 PLC 点位探针与跨族扩池封存** | **当前主推 · 待审批启动** | 先对 3–5 机探针核查 `IDRecipe`、`PressureSetpoint`、**`PT100T / EST / ADTT`**、`DM_Delta/MinMax`、`StatusValveVacuum`、`CTC/MoldSegment/Duration*`（剔除 `DM_TempAvg`），再分层扩池 15–25 机并物理封存 4–6 台盲测机（含 `CUF13`、`CU509` 待核） | [T03-B02 探针单](docs/plans/T03-pinhole-leak/active/B01-local-multichannel-observability/REPORT.md) · [T03 计划](docs/plans/T03-pinhole-leak/PLAN.md) |
| 分硬件族无监督主线与低自由度融合消融 | 未启动 | 按 A/B/C 族严格留机对比 `U1/U2/U3`（零沙眼标签）与 `S1`（3–6 非负权重），单族可观测事件 `<80` 起禁止上 LightGBM | [T03-B03](docs/plans/T03-pinhole-leak/METHODOLOGY.md) |
| 与 `T02` 并联共存联合标定与两级告警验证 | 未启动 | 联合并集共形标定确保 `P(T02 OR T03)<=5‰`，并评估二级外检提示降长链废胎收益 | [T03-B04](docs/plans/T03-pinhole-leak/PLAN.md) |
| 封存新机盲测与三级落地决策书 | 未启动 | 一次性零调参盲测、诚实界定软件物理上限并交付软件/PLC/硬件三级方案 | [T03-B05](docs/plans/T03-pinhole-leak/PLAN.md) |

## 交接记录

### 序号 02 · 已接收（2026-12-30 下午 · 小汪直聊授权接管 T02）

- **交接方向**：Codex（已完成 `T02-B03-R04` 停笔） -> Antigravity 直聊窗口（哈基米，唯一实施与总台账写者）
- **触发依据**：管理层将非沙眼目标修订为“首胎检出 `>= 95%`、单机误报 `< 10.0‰`”，小汪明确授权由本端接管 `T02` 并立即打响 `T02-B04`（阶段 1 攻坚），同步由小汪向现场申请全量 PLC 点位清单与新曲线。
- **范围与隔离**：本端新增产物严格隔离于 `docs/plans/T02-fleet-cross-machine-leak-pred/active/B04-high-recall-10pm-frontier/`、`experiments/t02_fleet_learning/b04_high_recall_10pm/`、`experiments/t02_fleet_learning/results/b04_high_recall_10pm/` 与 `reports/figures/t02/b04/`；原 `B01–B03` 全部代码与锁定输出只读保留；`src/`、`configs/`、`data/raw/`、`experiments/h0_snapshot_20261219/`、`CU410` 封存与 `CU412` 隔离不变；`T03` 沙眼仍由本端独立维护。
- **顺延映射**：新增 `T02-B04`（10‰ 算法极限攻坚与多通道底座），原未启动 `B04 / B05 / B06` 顺延为 `B05 / B06 / B07`。

### 2026-12-30 上午并行分工（历史记录）

- **Codex 负责非沙眼测试。** 写区为 `docs/plans/T02-fleet-cross-machine-leak-pred/`、`experiments/t02_fleet_learning/` 和本地 `data/interim/t02_dataset/`。接续运行 `case_replay/20261230_094743`，先按[收件清单](docs/plans/T02-fleet-cross-machine-leak-pred/active/B01-B02-12m-lomo-foundation/REPORT.md#case-replay)核验曲线，待核标签不能进入训练或标定。
- **T02-B03-R04 已完成。** 固定三台 PT100 规则迁移回原 12 机，严格逐折用另外 11 台训练并复现 C1。原 6 条漏检首胎没有补回，首胎 30/36，误报 87/35,539。CU914 8.19‰、CU512 5.87‰，停止把前段降温筛查并入主线。结果、6 条漏检表和连续报警段见 [R04 报告](docs/plans/T02-fleet-cross-machine-leak-pred/active/B03-first-tire-cooling/T02_B03_REPORT.md#r04)。
- **T02-B03 后续边界。** R03 的 CUG07、CUF02、CUC02 仅作为胶囊内 PT100 的已知案例结果，首胎 3/3、目标胎 8/8。下一步需要新的同通道连续时段和完整病因标签，禁止继续用这 3 台和这 8 条胎调参。原 12 机 C1 主线保持不变。
- **沙眼独立大任务（`T03`）由 Antigravity（哈基米）完成第一阶段 `T03-B01`（`R01+R02`）正式封盘结项（2026-12-30）。** `R01` 与 `R02` 均在 `labels_read_before_lock = 0` 下完成 7 机 21,454 周期全盲回放并锁定散列（`10/10` 强制因果与漂移单测全通过），确立 `DetrExh_Peak/RMS + RegimeNormM3` 为优胜零标签底座，交付 [B01 封盘报告](docs/plans/T03-pinhole-leak/active/B01-local-multichannel-observability/REPORT.md)、[T03 总报告](docs/plans/T03-pinhole-leak/REPORT.md) 与 [T03 方法论 v2.2](docs/plans/T03-pinhole-leak/METHODOLOGY.md)。专属写区严格限于 `docs/plans/T03-pinhole-leak/`、`experiments/t03_pinhole_leak/`、`data/interim/t03_pinhole/` 与 `reports/figures/t03/`，零改动 Codex 的 `T02` 写区及历史只读资产。下一步待小汪确认后正式启动 `T03-B02`（先探针核查 `IDRecipe`、`PT100T/EST/ADTT`、`DM_Delta/MinMax`、`StatusValveVacuum` 等未导出点位，显式剔除已证伪的 `DM_TempAvg`；新报表 `CUF13` 4 胎与 `CU509` 3 胎归入 `T03-B02`，严禁与 `CUF02/CUF12` 混用）。
- 此次仅同步分工与测试进度，不代表另一端已启动实验，不变更总协调窗口或封存范围。后续由原协调窗口汇总分支增量。

### 原交接记录

此处的 B03、B04 均指单机预测的历史任务。

- **序号 01 · 已接收** · 来源：Codex 直聊（阿霜，已完成 `B04` 两批离线复验并停笔） -> 目标：Antigravity 直聊（哈基米） · 接收时间：2026-12-29 UTC+8 · 总状态当前唯一写者：Antigravity 直聊（哈基米）
- **交接范围**：主项目根 `e:/新建文件夹/实习/capsuleLeakPred` 下的总状态、`T01`（单机无监督主线）与新立项大任务 `T02`（全厂跨机台池化主线）；子项目 `water_discharge_video/`（`V01`）已于 2026-12-28 独立由本端接收并维护自身状态，与 `T01/T02` 隔离
- **接续限制**：主线 `src/`、`configs/`、[冻结 H0 快照](experiments/h0_snapshot_20261219/manifest.json)、`B03`/`B04` 已锁定产物及全部 `data/raw/` 保持只读；`CU410` 继续封存、`CU412` 保持隔离；严禁在 `B04` 四机上事后调参；暂停一切反向派单；本地未提交改动未经小汪确认不擅自提交
- **本段用量**：Antigravity 直聊单人独立推进

## 关键底层事实与已证伪路线（新窗口必读，勿重复踩坑）

### 1. 现场采集与硬件事实（2026-12-29 双重核实）
- **10 秒降频铁律**：全部 15 台已查主厅数字编号老机台（`CU107, CU109, CU119, CU214, CU215, CU308, CU412, CU413, CU414, CU421, CU511, CU512, CU809, CU914, CU920`）的检漏温度 `INF_TemperatureLeakyBladder_Actual` 虽现场 PLC 为 0.5s 采集，但历史导出库锁死 **`10.00s` 刷新**且传输链路短期无人能改；同批机台压力/阀门及字母区 `CUG02` 同后缀点位、`CUB17/CUF12/CUH23` 的 PT100 均为严格 **`1.00s` 刷新**。
- **跨机台四类热型差异**：I 型冷底噪型（`CU107`，60s 内平直）、II 型晚回温型（`CU512/CU308/CU809`，30s 内平稳）、III 型早回温型（`CU109/CU119`，20-30s 开始回温）、IV 型跨配方混型（`CU215/CU421`，早回温与晚回温配方交替）。

### 2. 已证伪与明确放弃的路线
- **放弃无漂移 14 天强制定期重训**：零漂移稳机上引发短标定池极值塌陷。
- **放弃强行砍掉 `21-30s` 评分窗**：拉低稀疏温度机 `CU308` 标定底线（`6.73 -> 1.63`）。
- **放弃按配方小样本独立重训 FPCA（`R2_PerRecipeFPCA`）**：~200 胎全协方差过拟合，`CU214` 误报由 `5.95‰` 恶化至 `15.86‰`。
- **放弃轻量按配方均值收缩（`S2b_RecipeMeanRecenter`）**：无净收益且令 `CU920` 增 2 误报。
- **放弃物理守卫蒙眼触发漂移**：漂移检测器必须观察原始统计越线。
- **放弃简单把物理门限从 `rise20 >= 2.5C` 延长为 `rise30 >= 2.5C`**：早回温机台 `CU215` 误报暴涨至 `39 (10.53‰)`。
- **放弃对早回温配方无条件解锁 `[21, 29s]` 物理护栏（`B05` 首轮 M1 教训）**：在 `20-29s` 已处正常开模回温悬崖的配方上放行 10s 量化跳变，令 `CU215` 误报反弹至 `9.45‰`；后续必须把物理护栏放行边界统一绑定至无悬崖安静地平线 `T_quiet(m, r)`。
- **放弃压力/阀位辅通道 `ramp_valve / ramp_err`（`B05` M5 筛选证伪）**：在 8 台开发机 27 起事件首胎 `0/27` 突破前 200 正常胎，3 起温度盲区首胎全无有效信号。
- **放弃 Route B `MiniROCKET-Fleet`（`T02 / B02` 证伪淘汰）**：在 10 秒零阶保持平阶信号上固定卷积核判别力严重退化，12 机 LOMO-CV 仅命中 `21/36` 事件、`22/59` 胎（`CU308 0/6`、`CU511 0/4`）。
- **放弃纯单机独立监督训练（`T02 / B02` 6 机 OOT 证伪）**：全厂 `70.6%` 机台全年仅 `0–2` 起非沙眼事件，即便在 6 台高发机上，仅用本机前半期历史训练也会因样本稀缺导致误报崩盘（无门控 `CU214 149.24‰`）或检出大跌（有门控首胎 `11/17`，显著劣于全厂联合 `14/17`）。
- **当前信号的局限（跨机预测数据准备，T02-B01）**：`CU119_E2` T1–T3、`CU214_E4` T1、`CU421_E1` T1–T2、`CU215-0002` T1–T4、`CU215-0005` T1 与 `CU107-0003` T1 共 `12` 胎在 P1–P4A 全部因果通道最优 `p = 0.060–0.336`，按当次分析未观察到充分信号，不能据此断定硬件的绝对上限。
- **放弃 `DM_TemperatureAverageLeakyBladder_Actual`（`T03-B01` 证伪淘汰）**：在 B 族三机 6 起沙眼上首胎与逐胎均 `0` 命中、误报 `9.88‰`，核查证实其于排气前 `-587s..-139s` 中段即已更新完毕，不含排气段检漏信息；`T03-B02` 改探 `DM_Delta/MinMax`。
- **放弃无配方 `P3` 压降（`p3_dp100s/std`）、全宽极值（`dt_max_45/60`）与未对齐单用 `P4B` 负压作为首胎单指标（`T03-B01` 证伪）**：前两者误报 `10.5–20.6‰` 且首胎 `0/10`；未对齐 `P4B` 负压首胎 `0/7`（虽居 `CUF12` 两起首胎首位 `1.75%/6.87%` 并命中 `T2`，须先补 `IDRecipe` 与 `StatusValveVacuum`）。
- **明确新胶囊胎面微孔现有传感器盲区（`T03-B01` 界定）**：`CU512`（4 胎，`0 bar` 截断无负压）与 `CUG02`（13 胎，具备 1s 温与含负压内压）在全周期 24 通道及 `R01+R02` 全部无监督路线上首胎均无 `<=5‰` 信号，不得靠黑盒模型强行过拟合。
- **放弃 `DetrExh_FPCA` 与双层嵌套共形 `M2_Tippett/TruncFisher`（`T03-B01-R02` 阶梯消融淘汰）**：在去漂移排气波形上，极简零参数 `DetrExh_Peak / DetrExh_RMS + RegimeNormM3` 全面优于复杂度更高的去漂移 FPCA 及双层共形融合（后者因秩压缩及未对齐真空噪声反伤 `CUF12` 误报）。

---

## 不可触碰边界与本地状态说明

- **主线与数据红线**：`src/`、`configs/`、[冻结 H0 快照](experiments/h0_snapshot_20261219/manifest.json)、**[冻结主线 `R02_Online_U2c` 清单](experiments/t02_fleet_learning/results/b06_universal_calibration/MAINLINE_FREEZE_v1.json)（`b04_high_recall_10pm/` 与 `b06_universal_calibration/` 全量代码及锁定结果正式封存只读，后续 `T02-B07+` 严禁触碰）** 与 `data/raw/` 保持只读零改动。`CU410` 继续封存，`CU412` 隔离，单向独立推进不向外部智能体派单。
- **B04 限制与已知待核**：`CU215` 09-16 01:44 记录归属 09-15 生产日，班次和原因待核，单列不入正常参考/正例/反馈；`B04` 首批与第二批锁定输出原样保存在 `experiments/b04_independent_blind_test/`，严禁覆盖。
- **本地缓存与未入库资产**：5 台多配方开发机缓存已重建于 `data/interim/b03_cache/`（`CU914, CU920, CU214, CU421, CU511`，均受 `.gitignore` 保护）；`experiments/b05_cadence_adaptive/` 保留全部 `B05` 首轮代码、单测与结果表。
- **并行可选支线（暂缓）**：待同事提供沙眼算法连续打分与误报分布后，另行评估分级融合策略。
