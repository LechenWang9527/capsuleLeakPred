# 单机预测（T01）研究计划

- **所属阶段**：第四阶段（模型与特征联合筛选优化），承接 [项目总规划](../../PROJECT_ROADMAP.md#非沙眼泄漏工作安排)
- **核心配套文档**：[方法论 METHODOLOGY.md](METHODOLOGY.md) · [总报告 REPORT.md](REPORT.md)
- **第四阶段 · 单机预测（T01）保留作对照。** 依次完成现场取数、双机基准复现、配方分组、独立机台复验和自适应窗口试验。最后一项在 CU215 误报 9.45‰，超过 5‰，暂缓后续迭代。当前工作见[跨机预测的三轮进展](../T02-fleet-cross-machine-leak-pred/REPORT.md#rounds)和[新旧方案对照](../T02-fleet-cross-machine-leak-pred/REPORT.md#comparison)。
- **协调与写权**：Antigravity 直聊（哈基米，2026-12-29 交接序号 01 已接收）；`B03` 与 `B04` 历史产物保持只读

## 1. 目的与受益者

面向硫化车间非沙眼胶囊泄漏监测场景，在已有历史数据自动建模主线 H0 上，查清现场疑似高误报机台（CU914、CU920）与三起非沙眼报警案例（CU214、CU421、CU511）的真实成因，并在不损伤正常稳定机台表现的前提下完成离线改进与复验。

## 2. 范围、基线与整体验收

- **研究范围**：仅负责非沙眼胶囊泄漏；沙眼专项已于 2026-12-24 移交其他同事，历史结果保留于 [docs/archive/pinhole_transferred/](../../archive/pinhole_transferred/)。
- **冻结基线**：H0（`H / G1_local_T2 / D_temp_pc3_joint / fpca_plus_a`，快照 `experiments/h0_snapshot_20261219/manifest.json`）。所有新数据先按冻结 H0 原规则回放，改进候选单独命名、单独归档。
- **方法论与验收口径**：统一执行 [METHODOLOGY.md](METHODOLOGY.md)（v2.0）：
  1. 以首条确认非沙眼泄漏胎为核心，同时报告首胎检出、整起事件检出、逐胎检出与首次报警相对下一胎时间（区分生产中及时报与结束后及时补报）；
  2. 每台机单独控制误报率：每千条可评分正常参考胎误报不超过 5 条，不得以合计数掩盖单机失效或以缩覆盖换低误报；
  3. 同步报告可评分覆盖率、工况稳定性与正常稳定机（如 CU109、CU119、CU308）回归结果，未解释的退化不通过；
  4. 参与改进的问题机仅作开发与时间外验证，泛化须经未调参独立机台与新时段复验；CU410 继续封存，CU412 保持隔离。

## 3. 分支路线与活跃索引

按 [METHODOLOGY.md](METHODOLOGY.md) 的“先取数对齐 → 再五层漏斗归因 → 再单因子对照 → 最后独立复验”顺序推进，各分支独立建档、结项后移入本任务 `archive/` 并汇总至 [REPORT.md](REPORT.md)：

| 子任务 | 分支目标 | 前置依赖 | 当前状态 | 入口 |
|---|---|---|---|---|
| 现场取数（T01-B01） | 现场标签收件验收（NCM354 + FC60 补导）与连续曲线/生产台账取数对齐 | 无 | **阶段收口**（12 月全分类 FC60 与 CU914/CU920 40 天曲线已验收；待后续按需补导三起案例 30 天曲线） | [PLAN](active/B01-field-data-intake/PLAN.md) · [REPORT](active/B01-field-data-intake/REPORT.md) |
| 双机基准复现（T01-B02） | 冻结 H0 在 CU914 与 CU920 上的同口径复现与 L1–L5 五层漏斗逐机归因（含 11/25 真泄漏与 5 次真实配方切换检验） | `B01` 两机 40 天曲线与全分类 FC60 到齐（已满足） | **已完成**（CU914 `4.45‰` 且 11/25 真泄漏 `5/5` 命中；CU920 `0.00‰`；5 次换配方均 0 误报） | [PLAN](active/B02-cu914-cu920-h0-replay/PLAN.md) · [REPORT](active/B02-cu914-cu920-h0-replay/REPORT.md) |
| 配方分组（T01-B03，含第 2 轮） | 基于 `INF_IDRecipe_Actual` 的多配方动态门槛、全周期长短自适应与影子门禁换血八机单因子消融（含首轮与 `B03-R2` 缺陷修补） | `B02` 归因与 `B03-RECIPE-CASES-20261225-01` 三案例 40 天曲线到齐（已满足） | **已完成（`B03-R2` 全面达标）**：终版 `R2_S4b_DriftShadow_RF2p5C` 老三机 `1/1/0` 零退化反超老版 `2/1/0`、新 5 机误报 `273 -> 10`（降 96.3%，全员 `<= 1.06‰`）、7 台稳机 0 无谓重训、切换前 50 胎全 0 误报、最长连报 `<= 1`、事件级检出 `27/27`、首胎级检出 `24/27` | [PLAN](active/B03-recipe-id-utilization/PLAN.md) · [REPORT](active/B03-recipe-id-utilization/REPORT.md) · [PLAN_V2](active/B03-recipe-id-utilization/PLAN_V2.md) · [REPORT_V2](active/B03-recipe-id-utilization/REPORT_V2.md) |
| 独立机台复验（T01-B04） | 在未参与开发的机台验证首胎检出、误报与逐段覆盖 | 首批证据不足。第二批 CU107 新增首胎漏报，两机末段覆盖低于 99.5% | **复验完成，未通过** | [计划](active/B04-independent-blind-test/PLAN.md) / [第二批报告](active/B04-independent-blind-test/REPORT.md#第二批双机复验结果) |
| 自适应窗口（T01-B05） | 面向 10 秒低频刷新与跨机台热型差异的自适应安静窗、触发对齐超额护栏、一维局域偏差分与采样步长自适应相位容差升级（含影子窗重叠修复与 M5 筛选） | `B04` 失败归因与现场 10s 刷新实锤（已满足） | **首轮部分有效，触发停止条件收口**：Gate 1 八机全面达标（老三机 `0/1/0`、新五机总误报 `5` 最差 `0.70‰`、9/9 单测 + 4/4 压测全过、M5 淘汰）；Gate 2 `CU107` 跃升至 `7/8` 胎 `4/4` 事件（`0.46‰`）、`CU512/CU809 0.00‰`，`CU215` 消除 4 连报但总误报升至 `9.45‰`（已查明系早回温悬崖 `[21,29s]` 未绑定安静地平线） | [计划](active/B05-cadence-aware-adaptive-window/PLAN.md) · [报告](active/B05-cadence-aware-adaptive-window/REPORT.md) |
