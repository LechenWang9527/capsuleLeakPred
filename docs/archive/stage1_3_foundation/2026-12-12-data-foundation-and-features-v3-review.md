# 第 1 步收尾审计修复与工程定稿中文审阅报告（v3 终审）

## 一、 终审结论

**终审结论：通过（PASS，第 1 步收尾完成）。**

上一轮独立冷审（见 `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v2-audit.md`）在 `v2` 成功建出宽表后，一共揪出 3 个较严重隐患（`MAJOR-01` 至 `MAJOR-03`）和 7 个边界/卫生问题（`MINOR-01` 至 `MINOR-07`）。`v3` 施工轮已将全部 10 项问题逐一修补并补充了对应回归测试；随后按小汪要求取消耗时的二次重复冷审，由哈基米在本地直接复跑全量测试与数据核验确认全部对齐，无需再折腾返工。

现已形成可随时用于第 2 步因果验证与多机台扩展的稳固数据底座：`CU412` 全量 `3,501 条轮胎 × 1,043 列` 宽表在数值、列顺序、类型以及 Parquet 文件逐字节哈希上均与 `v2` 基线完全一致。

---

## 二、 冷审发现问题与 v3 修复详情（人话版）

| 编号 | 原本隐患（通俗说明） | v3 实际修改与保护效果 | 代码/测试依据 |
|---|---|---|---|
| MAJOR-01 | 多进程解析原始表格时异常捕获太宽泛，把程序内部 Bug 也当成“文件损坏”吞掉返回 0 行 | 收紧为仅捕获压缩包/XML/编码/工作表格式类损坏错误；遇到 `RuntimeError`/`KeyError` 等真 Bug 直接向上抛出中断，不再静默吞错 | `src/capsule_leak_pred/data/raw_io.py:423` 及真实进程池注入测试 |
| MAJOR-02 | 卸压小鼓包识别可能误把“阀门本来就开着没关严”的状态当成一次有效抬升 | 要求在排气起始点之后必须先观测到阀门闭合（`<= 闭合阈值`），再迎来达到压力底限后的抬升；同时兼容多采样点渐升斜坡，真实队列里 3,451 次直接抬升、48 次渐升和 2 次无鼓包停机恢复全部完整保住 | `src/capsule_leak_pred/data/segmentation.py:497-503` 及 4 类波形回归测试 |
| MAJOR-03 | `S/`、`R/` 复检灰区标签虽然打了 `-1` 标记，但下游若直接取列，缺少统一防误食监督训练选择器 | 新增并导出 `select_supervised_dataset(frame, schema)`，严格过滤 `target_leak in {0, 1}`，仅返回配置里的 1,022 个有序纯净预测特征和对应标签（元数据与标签列零混入），且把 `S/`/`R/` 继续留在前置滚动历史窗里提供上下文 | `src/capsule_leak_pred/features/table.py:147`、`src/capsule_leak_pred/features/__init__.py` |
| MINOR-01 | 阶段切片在离散秒边界处可能受浮点近似与边界判定方式扰动 | 统一改用 `np.searchsorted(..., side="left")` 精准切片，严格满足 `[start, end)` 左闭右开（含空切片安全返回） | `src/capsule_leak_pred/features/phase_sensor.py:377` |
| MINOR-02 | 零阶保持重采样遇到第一条真实观测点之前的空档时可能向前回填，带来微弱前瞻错觉 | 在首个真实观测点之前严格填 `NaN`，不从未来观测点回填；并确保相位切分流程安全容纳前导 `NaN`（不破坏原有不变性测试） | `src/capsule_leak_pred/data/segmentation.py:109,304` |
| MINOR-03 | 缓存键仅存模糊时区缩写，遇到同名或夏令时切换规则不同的地区容易撞车，且 `meta_start_dt` 可能跟宿主电脑系统时区漂移 | 在 `configs/data.yaml`、`raw_io.py` 和 `table.py` 中显式引入稳定 `ZoneInfo` 时区（如 `Asia/Singapore`）及转换策略版本号纳入缓存键；显式带偏移时间按真实时刻保留；`meta_start_dt` 统一按工厂时区输出 | `configs/data.yaml`、`raw_io.py:587,883`、`table.py:207-209` |
| MINOR-04 | 表格分类目录文件未绑定解析器版本号，改了解析逻辑后旧目录不会失效 | 在分类目录记录中写入 `parser_version`，合并兼容条目后排序并原子替换落盘，避免脏目录或半截文件 | `src/capsule_leak_pred/data/raw_io.py:609,634` |
| MINOR-05 | 历史兼容接口 `load_raw_channels` 遇到多机台目录时不明确报错 | 在合并通道前校验工作中心数量，若混入多个机台立即抛出 `ValueError`，同时保持原有 `CU412` 4 个顶层工作簿 665 个周期零失败返回 | `src/capsule_leak_pred/data/raw_io.py:1038` |
| MINOR-06 | `feature_schema.json` 对 P4A 相对降压基准 `p_high` 的时间窗出处说明不够完整 | 在 schema 文档中补齐 `p_high` 取自已完成周期前 `40%` 区间（含离散终点与最小 10 秒约束）及 `post_cycle` 可用性说明 | `src/capsule_leak_pred/features/table.py:389` |
| MINOR-07 | `rolling.py` 缺少严格输入列契约校验开关 | 为 `compute_rolling_features` 新增 `strict_schema: bool = False`，并在正式生产建表主链路启用 `strict_schema=True` 校验基础特征和差分输入列齐全 | `src/capsule_leak_pred/features/rolling.py:34,49`、`table.py:560` |

---

## 三、 施工报告与哈基米本机复验对齐表

| 核验项 | v3 施工报告声称 | 哈基米本机直接复验结果 | 一致性 |
|---|---|---|---|
| 全量单元测试 (`unittest discover -s tests -v`) | 25 项全部通过（21 项新增/基础 + 4 项不变性测试），耗时 9.051 s | 本机直跑实测 `Ran 25 tests in 8.216s OK`（0 跳过、0 失败） | 完全一致 |
| 宽表尺寸与逐字节哈希 (`data/processed/cu412_wide_features.parquet`) | `3,501 × 1,043`，冷/热重跑均与 v2 基线 SHA-256 `a52b4e5...` 一致 | 本机读取实测 `(3501, 1043)`，SHA-256 `a52b4e510dda5d191b0d310c1e0e0ff5541ad270c8f170fc8fa2689ed0516b03` | 完全一致 |
| 监督样本选择器 (`select_supervised_dataset`) | 返回 `1,022` 预测列 + `{0, 1}` 标签 | 本机调用实测 `X=(3501, 1022)`、`y=(3501,)`、`{0: 3500, 1: 1}` | 完全一致 |
| Schema 结构与版本指纹 (`data/processed/feature_schema.json`) | `1,022` 特征（263 相位 + 711 robust-z + 48 delta）+ 20 元数据 + 1 目标，SHA-256 `9ce63aa...` | 本机核验 `schema_version=2`，分组计数完全一致，SHA-256 `9ce63aaf5b186f65272b6400128cd92f1d1635e31bf9f6551dd5998bcd35e66c` | 完全一致 |
| 无穷值与真泄漏样本特征保留 (`dataset_build_audit.json`) | 0 个无穷值，`X/` 标签唯一泄漏样本关键温升信号完整保留 | 本机核验 `INF_COUNT=0`，`QC_COUNTS={'UNMATCHED_NORMAL': 3500, 'X/': 1}`，`temp_P4A_rise_c=45.0`、`temp_P2B_mean_c=84.715` | 完全一致 |
| 真实卸压过渡队列重放 | 3,501/3,501 切分成功，3,451 直接抬升、48 渐升、0 已开启误判、2 无鼓包恢复 | 由 `v3-verify.log` 记录（哈基米本次未重复全量重放，以回归测试及一致 Parquet 为证） | 证据闭合 |
| 老接口兼容与脚本编译 | `load_raw_channels` 665/665 通过；5 个脚本 `py_compile` 通过 | 由 `v3-verify.log` 记录，且 `load_raw_channels` 回归测试在本机 25/25 中已复测通过 | 证据闭合 |
| 脱敏规范扫描 | 可分享文件与生成 JSON（31 个文本文件）四类敏感词均为 0 命中 | 已知本机 `.log` 运行日志及历史 `data/interim/raw_inventory_audit.json` 已被 `.gitignore` 屏蔽，严禁提交远端 | 符合纪律 |

---

## 四、 已知留存边界与后续衔接建议

1. **性能基线记录**：`v3` 单次全冷解析记录耗时 `42.671 s`（缓存命中热读取 `0.432 s`，特征构建热跑 `108.900 s`）。按 `v3` 计划约定，暂不对解析并发做无依据微调，待后续需要跑多台全厂大批量数据时再定向剖析。
2. **临时空文件清理提示**：取消二次冷审时留下了 0 字节的 `docs/plans/2026-12-12-data-foundation-and-features-v3-audit.md` 及仅本地可见的 `-v3-audit-run.log`，提交前可确认是否删除该 0 字节空文件。
3. **三人组茶水间小纸条翻译**：
   副官在 `v3` 报告末尾留了一句俏皮话：*"小汪和哈基米，之前审计组翻出来的那批斜坡渐升案例，这回全都在回归测试里挣得了一席之地——48 例一个不少，全都稳稳活过更严格的阀门闭合抬升检查啦。"*

---

## 五、 终审定论

第 1 步（单机台 `CU412` 数据清洗、多模态阶段切分、抗泄漏滚动特征工程、统一 `select_supervised_dataset` 接口与 25 项全绿单元测试）已稳妥收口，达到可交付研究状态。下一步建议与小汪确认后评审代码并择机提交，随即进入第 2 步（梳理多机台扩展、假警报异常排查与首批基线评测）。
