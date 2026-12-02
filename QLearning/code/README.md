# Q-learning 编程实验

完成基础更新后，进入[章节实战：分步代码、训练与独立评价](../practice.md)。

先完成[Python 从零分步教程](tutorial.md)和[最小脚本](from_zero.py)，再扩展到下文的完整实验。

Python 3.10+ 标准库即可运行。完整实现见 [q_learning.py](q_learning.py)。

## 1. 从仓库根目录运行

```bash
python QLearning/code/q_learning.py
python QLearning/code/q_learning.py --method sarsa
python QLearning/code/q_learning.py --alpha-schedule visit
python QLearning/code/q_learning.py --gamma 0.3
python -m unittest discover -s QLearning/code -p test_q_learning.py -v
```

独立 Q 表控制，固定 ε=0.2；行为持续探索，贪心评价另算。宝箱转移与奖励确定，算法无网络、回放或目标网络。

## 2. 参数与产物

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--method` | qlearning | 或 sarsa |
| `--episodes` | 10000 | 回合预算 |
| `--alpha` | 0.1 | 常数步长 |
| `--alpha-schedule` | constant | visit 使用每状态动作 1/N；此时忽略常数 alpha |
| `--epsilon` | 0.2 | 固定行为探索率 |
| `--gamma` | 0.9 | 折扣 [0,1]，本宝箱有限时域允许 1 |
| `--eval-episodes` | 5000 | 每种独立采样评价预算 |
| `--log-every` | 100 | 曲线记录间隔 |
| `--seed` | 0 | 训练局部 RNG |
| `--output` | runs/qlearning/方法_seed种子 | 输出目录 |

并列最大值均匀分配。SARSA 的下一行为动作采样一次并保存到下一步；Q-learning 不使用这个动作构造目标。评价种子为训练种子+10000/+20000，评价不改变 Q。解析 Q* 仅诊断，不参与更新。constant 默认在确定性环境表现精确，不代表随机任务普遍精确收敛。

程序写 `config.json`、`result.json` 和 `learning.csv`。默认目录没有编码所有参数，重复运行会覆盖；比较配置时必须另设 `--output`。`runs/` 已被 Git 忽略。

## 3. 单因素实验

先跑三个种子，再只改变 α、γ 或 ε，保留相同任务和回合预算。报告原始各种子 Q 表、访问计数，以及探索行为与贪心策略各自的解析/采样评价。改变 γ 后最优动作也可能改变；不要要求单条轨迹等于期望。

[验证记录](validation.md) · [理论讲义](../README.md) · [编程教程](tutorial.md)
