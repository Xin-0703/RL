# 本次课程扩充验证记录

验证日期：2026-11-30。Windows、Python 3.11.7，CPU。除 DQN 使用 PyTorch 外，其余最小脚本与新增完整实验只需标准库。

## 最小示例

`python Programming/check_examples.py`：十章全部通过。每份脚本各自启动 Python 进程，运行代码中的数值断言，核对单步更新或固定问题的结果。DQN 额外验证四条固定转移的网络优化与目标网络无梯度；该结果不代表完成通用环境的训练评测。

## 单元测试

从仓库根目录对每章执行 `python -m unittest discover -s <章节>/code -p "test*.py"`。

| 章节 | 通过数 |
| --- | ---: |
| MDP | 15 |
| DynamicProgramming | 14 |
| MonteCarlo | 13 |
| TD | 5 |
| QLearning | 5 |
| DQN | 6 |
| PolicyGradient | 13 |
| ActorCritic | 12 |
| TRPO | 9 |
| PPO | 12 |
| 合计 | 104 |

新增测试重点是 TD/MC 目标差异、真正终止与截断目标、随机游走解析方程、Q-learning/SARSA 的目标差异、并列探索概率、探索行为与贪心评价分离。其余章节复用原有测试；未重新训练全部原有算法。

## 新增完整训练入口

以下配置均实际执行命令行入口，并检查 `config.json`、`result.json`、`learning.csv` 三份产物非空。共同指定独立的 `--output runs/new_chapters/cli/<配置名>`，其余未列参数采用默认值。

| 入口与参数 | 结果 |
| --- | --- |
| `TD/code/td.py` | RMSE 0.468967 |
| `TD/code/td.py --method mc` | RMSE 0.484691 |
| `TD/code/td.py --env walk --gamma 1` | RMSE 0.041043 |
| `QLearning/code/q_learning.py` | 贪心解析 J=6.2，行为解析 J=4.908 |
| `QLearning/code/q_learning.py --method sarsa` | 贪心解析 J=6.2，行为解析 J=4.908 |
| `QLearning/code/q_learning.py --alpha-schedule visit` | 贪心解析 J=6.2，行为解析 J=4.908 |
| `QLearning/code/q_learning.py --gamma 0.3` | 贪心解析 J=3，行为解析 J=2.804 |

TD 的常数步长末次误差会波动；Q-learning 的结果来自两步确定性宝箱任务。多种子结果和范围说明见 [TD 记录](../TD/code/validation.md)与 [Q-learning 记录](../QLearning/code/validation.md)。

另外核对仓库 Markdown 的本地文件链接、章节锚点、代码围栏与数学块配对，并运行 `git diff --check`。

[返回编程路线](README.md)
