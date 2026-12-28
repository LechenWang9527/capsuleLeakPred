# 文档归档索引（docs/archive）

本目录集中存放已结项的历史实验计划、结果报告、旧版交接文档及已移交专项资料。全局总流程与六阶段规划在 [PROJECT_ROADMAP.md](../PROJECT_ROADMAP.md)；当前在研大任务及其专属方法论与总报告统一位于 [docs/plans/T01-non-pinhole-leak/](../plans/T01-non-pinhole-leak/PLAN.md)。

## 目录分类

| 目录 | 归档内容 | 关键结论与保留反例 |
|---|---|---|
| `handoffs/` | `HANDOFF_TO_GPT.md`（12-11）、`HANDOFF_TO_GEMINI.md`（12-15） | 启用根目录 [PROJECT_STATE.md](../../PROJECT_STATE.md) 前的旧跨端交接记录，仅留档备查 |
| `stage1_3_foundation/` | 2026-12-11 至 12-15 冒烟联调、数据底座 v1–v3、特征初评（含 artifacts）、CU412 step2/step3、CU308 基准、在线 P4A 探索 | 保留宽表与字段清单（[data-foundation-v3-report](stage1_3_foundation/2026-12-12-data-foundation-and-features-v3-report.md)）及早期单机探索证据；历史过程 `.log`、0 字节空文件及 `__pycache__` 已按小汪批示清理 |
| `stage4_h0_history/` | 2026-12-16 至 12-19 原阶段四/五方法底座（[phase4_methodology.md](stage4_h0_history/phase4_methodology.md)）、特征筛选、联合选型 v1–v2、跨机与弱信号 v3–v4、及时预警 v5、冷启动初筛 | 确立冻结主线 H0（19/20 首胎、3/7,642 正常参考胎误报），保留 CU119 四连胎前三条漏检及 Z 零历史未过 F3 的反例（见 [v4 结果](stage4_h0_history/2026-12-18-reference-weak-leak-v4-results.md)、[v5 结果](stage4_h0_history/2026-12-19-h-timely-warning-v5-results.md)） |
| `segmentation/` | 2026-12-22 [压力排气锚点 v1](segmentation/2026-12-22-pressure-exhaust-anchor-v1.md)、[自适应九阶段 v1](segmentation/2026-12-22-adaptive-nine-phase-v1.md) | 方案 B 恢复排气定位，八机回放完成；卸胎脉冲、抽真空边界与现场判段真值仍待核实 |
| `pinhole_transferred/` | 2026-12-21 至 12-23 沙眼专项三轮计划（H0 测试、可辨识性 v1、三方向 v2、工况条件 v3）及三份 `DeepSeek_*.md` 沙眼导出工单 | 2026-12-24 起沙眼专项已移交其他同事；三轮开发回放均无跨机首胎替换候选，保留为历史记录 |
