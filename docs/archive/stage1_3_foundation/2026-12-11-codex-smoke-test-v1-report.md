# Codex 派单流程冒烟测试报告（v1）

## 1. 一句话结论

达到，指定的 `gpt-6-luna` / `max` 子代理成功回传，双方均盘点出同一个文件和同样的 4 个测试函数，Git 逐文件核验确认本轮只新增了这份中文报告。

## 2. 通俗总览

这次冒烟测试用一个小任务检查从读计划、派单到写报告的整条流程。主代理和子代理分别数了一遍 `tests/` 目录里的测试函数，双方找到了同一个文件和同样的 4 个函数。

这次盘点直接读取 Python 源码里的函数定义，涵盖开始时已有的未跟踪测试文件。未跟踪文件指已经存在于工作目录里、尚未加入 Git 记录的文件。按计划，本次只盘点定义，没有运行测试或访问 `data/` 下的内容。

## 3. 逐步完成情况

计划里的每一步都有对应的检查结果。子代理负责第一次盘点，主代理用另一种方法重新数一遍，并在写报告的前后检查 Git 记录的改动。

| 计划步骤 | 状态 | 做了什么、为什么，以及遇到的问题 |
| --- | --- | --- |
| 1. 派发子代理 | 完成 | 用 Codex 的原生派单工具创建 `/root/count_tests`，把任务限定为只读统计。工具接受了指定的模型、推理档位和独立上下文参数。子代理读计划时遇到中文显示乱码，按派单里给齐的统计范围完成了工作。 |
| 2. 主代理独立复核 | 完成 | 用 PowerShell 递归找文件，再逐行匹配函数定义。拿到子代理回执后，比较了文件路径、各文件函数名及顺序、各文件数量和总数，全部一致。 |
| 3. 派发失败处理 | 无需触发 | 派单成功，子代理交付了完整清单和执行命令。共派发 1 个子代理。 |
| 4. 检查 Git 状态 | 完成 | 写报告前，Git 状态与起始记录一致。写入后，短格式仍是同样的 13 条，逐文件记录从 23 条增至 24 条，只多出报告路径。 |
| 5. 写出中文报告 | 完成 | 把统计口径、两种方法、回执、Git 核验和遇到的问题都记录在计划指定的报告里，方便逐项复查。 |

## 4. 验证记录

两边对着同一目录各数了一遍，命令和结果都记录在下面。Git 状态用起始记录作参照，避免把工作区已有的修改误算成本次产出。

| 命令或调用 | 实际输出摘要 | 判定和含义 |
| --- | --- | --- |
| 主代理 `Get-Content -LiteralPath 'docs/archive/stage1_3_foundation/2026-12-11-codex-smoke-test-v1.md' -Encoding utf8`，以及 `Get-Content -LiteralPath 'AGENTS.md' -Encoding utf8` | 正常读到中文计划和仓库规范 | 通过，确认任务范围、验收条件和报告结构。 |
| `git status --short --branch` | 首行 `## main...origin/main`，后有 13 条状态记录 | 通过，建立起始记录。 |
| `git --no-optional-locks status --short` | 起始和写报告前均为相同的 13 条记录，退出码为 0 | 通过，写报告前的 Git 短格式状态与起始记录一致。`--no-optional-locks` 禁用 Git 可选的锁和索引刷新写入。 |
| `git --no-optional-locks status --short --untracked-files=all -- . ':(exclude)data'` | 起始和写报告前均为相同的 23 条逐文件记录，退出码为 0 | 通过，展开未跟踪目录，并把 `data/` 排除在这次逐文件核对之外。 |
| `Test-Path -LiteralPath 'docs/archive/stage1_3_foundation/2026-12-11-codex-smoke-test-v1-report.md'` | `False` | 通过，写报告前目标路径不存在。 |
| `collaboration.spawn_agent` | 返回 `{"task_name":"/root/count_tests"}`，随后收到该子代理的最终回执 | 通过，原生派单和回传链路都跑通。 |
| 子代理 `Get-Content -LiteralPath 'docs/archive/stage1_3_foundation/2026-12-11-codex-smoke-test-v1.md'` | 子代理回报中文显示乱码 | 该次读取的中文可读性检查未通过。子代理使用派单中写明的范围完成统计。 |
| 子代理 Python 盘点命令 | 回执列出 `FILE_COUNT` 对应 1，`FUNCTION_TOTAL` 对应 4，并带回文件和函数名 | 通过，返回第 5 节所列的完整结果。 |
| 主代理 PowerShell 盘点命令 | JSON 输出 `file_count = 1`、`function_count = 4`，文件对应的 `count = 4` | 通过，主代理独立得到完整清单。 |
| 主代理逐项对照两份清单 | `file_count_matches`、`total_matches`、`files_counts_names_and_order_match` 均为 `true` | 通过，数量、路径和名字全部一致。 |

起始的 Git 短格式输出如下。` M` 表示工作区里已有修改，`??` 表示尚未被 Git 跟踪。

```text
 M src/capsule_leak_pred/data/__init__.py
?? configs/segmentation.yaml
?? docs/archive/handoffs/HANDOFF_TO_GPT.md
?? docs/plans/
?? link.txt
?? reports/cu412_eda_v1/
?? scripts/plot_leak_case_comparison.py
?? scripts/plot_release_phase_zoom.py
?? scripts/plot_single_tire_phases.py
?? scripts/validate_ratio_segmentation.py
?? src/capsule_leak_pred/data/raw_io.py
?? src/capsule_leak_pred/data/segmentation.py
?? tests/test_segmentation_invariance.py
```

报告写入后再次执行了上表两条带 `--no-optional-locks` 的 Git 状态命令，退出码均为 0。短格式仍逐行匹配上面的 13 条记录，报告归在已有的 `?? docs/plans/` 条目里。逐文件输出从 23 条变为 24 条，没有减少任何条目，唯一新增行如下。文件范围验收通过。

```text
?? docs/archive/stage1_3_foundation/2026-12-11-codex-smoke-test-v1-report.md
```

主代理执行的 PowerShell 命令如下。`Select-String` 按指定的文字模式查找源文件里以 `def` 或 `async def` 声明、名字以 `test_` 开头的函数。

```powershell
$files = @(Get-ChildItem -LiteralPath 'tests' -Recurse -File -Filter 'test_*.py' | Sort-Object FullName)
$root = (Get-Location).Path
$results = @(
    foreach ($file in $files) {
        $matches = @(Select-String -LiteralPath $file.FullName -Pattern '^\s*(?:async\s+)?def\s+(test_\w*)\s*\(')
        [pscustomobject]@{
            file = $file.FullName.Substring($root.Length + 1).Replace('\', '/')
            count = $matches.Count
            names = @($matches | ForEach-Object { $_.Matches[0].Groups[1].Value })
        }
    }
)
[pscustomobject]@{
    file_count = $files.Count
    function_count = [int](($results | Measure-Object -Property count -Sum).Sum)
    files = $results
} | ConvertTo-Json -Depth 4
```

子代理回传的实际命令如下。抽象语法树（AST）是 Python 把源码拆成函数定义等结构后的表示，子代理用它识别函数定义。`python -B` 禁止 Python 写入字节码缓存，脚本从标准输入读取，直接解析测试文件的文本。

```powershell
@'
import ast
from pathlib import Path

root = Path('tests')
files = sorted(p for p in root.rglob('test_*.py') if p.is_file())
print(f'FILE_COUNT\t{len(files)}')
total = 0
for path in files:
    tree = ast.parse(path.read_bytes(), filename=str(path))
    names = [node.name for node in ast.walk(tree)
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and node.name.startswith('test_')]
    total += len(names)
    print(f"{path.as_posix()}\t{len(names)}\t{', '.join(names)}")
print(f'FUNCTION_TOTAL\t{total}')
'@ | python -B -
```

## 5. 关键结果与解读

两个代理都找到了 1 个测试文件、4 个测试函数。双方列出的路径和函数名，包括它们在清单中的顺序，完全相同。

| 测试文件 | 子代理计数 | 主代理计数 |
| --- | ---: | ---: |
| `tests/test_segmentation_invariance.py` | 4 | 4 |
| 合计（1 个文件） | 4 | 4 |

该文件中的 4 个测试函数为

1. `test_pressure_scale_invariance`
2. `test_severe_leak_zero_unload_bump`
3. `test_pre_downtime_vacuum_fallback`
4. `test_warmup_long_cycle_755s`

起始 Git 状态将该测试文件列为未跟踪，盘点直接扫描工作目录，因此把它纳入了统计。这里的数量按源码函数定义计。

## 6. 子代理分工

本轮只派了一个子代理，负责独立数清测试文件和函数。它用 Python 读取源码并回传了路径、函数名、数量、总数和实际运行命令。

| 子代理 | 模型 | 推理档位 | 任务和回执 |
| --- | --- | --- | --- |
| `/root/count_tests` | `gpt-6-luna` | `max` | 递归盘点 `tests/` 中的 `test_*.py`，返回 1 个文件、4 个函数、全套名称和 Python 命令。 |

推理档位（`reasoning_effort`）是派单工具控制子代理推理投入的设置。模型和档位以成功派单的工具参数 `model="gpt-6-luna"` 和 `reasoning_effort="max"` 为据，工具回执提供了代理路径，未单独返回运行时模型和档位。派单同时使用了 `fork_turns="none"`，表示子代理从任务指令开始，未继承主代理的对话。

## 7. 偏离计划之处与原因

计划要求按文件确认本轮只新增报告，普通的 Git 短格式会把已有未跟踪文件的目录压缩成一条记录。为看见文件级差异，主代理同时运行了展开未跟踪文件的状态命令。

两种状态视图都保留用于核验。项目日常要求同步远端，本轮按实施计划保留本地报告，未提交或推送。

## 8. 失败或未完成项的原因分析

子代理报告了一处中文显示问题，派单和盘点都成功完成。乱码出现在一次未显式指定编码的计划文件读取中，统计任务需要的目录、口径和禁区已经写进派单指令。

- 现象为子代理读取计划时看到乱码，主代理显式指定 `-Encoding utf8` 后正常读到中文。
- 已确认的事实是两次读取命令的编码参数不同。具体是哪一层采用了不合适的默认编码，本轮没有单独追查。
- 推测为子代理所在的 PowerShell 读取或展示环节使用了和文件不同的编码。
- 下次在 PowerShell 中读取这份中文计划时显式使用 `-Encoding utf8`。

## 9. 未决问题与风险

本轮两套统计结果一致，盘点没有遗留差异。两个代理都按源码定义清点函数，运行测试属于单独的工作。

Git 简短输出会折叠未跟踪的目录。后续复查本轮报告的文件级改动时，需要同时查看展开未跟踪文件的结果。

## 10. 建议的下一步

本次冒烟测试的记录可作为后续派单对照样例。再次复测时，子代理回执应继续带齐文件路径、函数名和实际命令，主代理可以据此直接逐项比较。

下次可在首轮检查就显式使用 UTF-8 读取计划，同时记录简短和展开的 Git 状态。这样能直接复查中文读取和单文件交付两个环节。
