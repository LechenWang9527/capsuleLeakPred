# capsuleLeakPred

胶囊泄露预测算法研究工程。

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
