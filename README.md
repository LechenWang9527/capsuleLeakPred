# capsuleLeakPred

本项目研究硫化机的非沙眼胶囊泄漏预警，重点看第一条泄漏胎能否报警，以及每千条正常参考胎误报多少次。

| 想了解什么 | 从这里进入 |
|---|---|
| 项目现在做到哪、还有什么没做 | [项目台账](PROJECT_STATE.md) |
| 六个阶段怎么划分，旧编号怎么读 | [总规划](docs/PROJECT_ROADMAP.md#stages) · [名称与编号](docs/PROJECT_ROADMAP.md#naming) |
| 单机和跨机方法哪个更好 | [首胎与误报对照](docs/plans/T02-fleet-cross-machine-leak-pred/REPORT.md#comparison) |
| 12 机开发与四台新机测试分别到哪一步 | [各轮进展](docs/plans/T02-fleet-cross-machine-leak-pred/REPORT.md#rounds) |
| 沙眼专项从哪里继续 | [交接分工](PROJECT_STATE.md#交接记录) · [上一轮沙眼回放结果](experiments/pinhole_conditional_v3/results.md) |

下面的“九阶段”指一条胎的硫化工艺过程。项目研发进度按总规划的六个阶段记录。

## 整台机自动划分九阶段

在仓库根目录运行，首次使用先执行 `python -m pip install numpy pandas PyYAML pyarrow tzdata`。

```powershell
python scripts/run_machine_phases.py CU109
```

把 CU109 换成机台号。脚本读取 `data/raw/batch_20261221/CU109/` 下唯一的原始 CSV。数据不随 Git 分发。文件在别处或有多个批次时，用 `python scripts/run_machine_phases.py CU109 --input "D:\exports\CU109.csv"` 指向实际文件。使用首行为站点、第二行为列名的原始多通道导出，通道按秒连续对齐，必须有实际压力和条码，温度和阀门可选。标签映射见 `configs/machine_phases.yaml`。

结果在 `data/processed/machine_phases/`，文件名含机台和采集起始时间。每个正整数条码首次出现时开始一胎，止于下一条码前，要求同批次条码唯一。最后一胎标记 `ends_at_file_boundary=True`，可能不完整。每行一胎，`start_time` 为条码起始时间（精确到秒），`p4a_at` 和 `p4a_confirmed` 分别为排气起点和确认时刻相对条码的秒数。判段最多回看条码前 90 秒，未确认时查看对应的 `*_reason`。同名结果不会覆盖。

## 一条命令划分单胎硫化九阶段

在仓库根目录运行。首次使用 Python 3.12 环境时先执行 `python -m pip install numpy pandas PyYAML tzdata`。

```powershell
python scripts/detect_phases.py cycle.csv -o phases.csv
```

每份 UTF-8 CSV 只放一胎，从条码出现的那一秒开始，到下一条码前截止。每秒一行，按时间排列。必填列 `pressure`（bar），推荐加 `temperature`（摄氏度），可选 `valve`（0 关、1 开）。缺测留空并保留该秒，脚本按行计时，不读取时间戳、不自动切胎。单胎模式不使用历史参考或条码前数据。

输出依次为 P0 定型、P1 升压、P2A 高压冷却、P2B 高压稳态、P3A 降压、P3B 中压保压、P4A 排气、B 卸胎脉冲、P4B 抽真空。`at` 是候选起点，`confirmed` 是算法能确认的时刻，均为从 0 开始的相对秒数。确认时间为空表示未确认，原因见 `reason`。省略 `-o phases.csv` 可直接在终端查看，指定文件时不会覆盖已有文件。

这是自适应判段候选，卸胎和真空边界仍待现场验证。命令只做判段，不运行 H0 泄漏预警。

## 目录结构

```text
capsuleLeakPred/
├── AGENTS.md                 # 工程风格、数据安全与实验可复现规范
├── README.md                 # 项目说明
├── .gitignore                # 版本控制忽略规则
├── configs/                  # 实验与模型配置
├── data/
│   ├── raw/                  # 不可变原始数据及 SHA-256 校验文件
│   ├── interim/              # 清洗与对齐后的中间数据
│   └── processed/            # 建模用特征与切分数据
├── docs/                     # 数据字典、方案设计与技术笔记
├── experiments/              # 实验运行记录、配置快照与评估结果
├── notebooks/                # 探索性笔记本（不作为正式流水线依赖）
├── reports/
│   └── figures/              # 出版级图表与分析报告
├── scripts/                  # 数据处理、训练与评估入口脚本
├── src/
│   └── capsule_leak_pred/    # 核心算法源码包
│       ├── data/             # 数据读取、校验与切分
│       ├── features/         # 特征工程
│       ├── models/           # 模型定义、训练与推理
│       ├── evaluation/       # 评估指标与误差分析
│       └── utils/            # 随机种子、日志与通用工具
└── tests/                    # 单元测试与防泄漏校验
```

## 原始数据说明

原始数据存放于 `data/raw/`，默认已被 `.gitignore` 排除在 Git 版本历史之外。本地可使用 `data/raw/CHECKSUMS.sha256` 核验文件完整性（同样不推送至远端），严禁原地修改原始文件。

## 工程规范

代码、日志、文档、图表及实验管理规范详见 [AGENTS.md](AGENTS.md)。
