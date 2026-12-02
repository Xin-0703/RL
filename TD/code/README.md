# TD 编程实验

完成基础更新后，进入[章节实战：分步代码、训练与独立评价](../practice.md)。

先完成[Python 从零分步教程](tutorial.md)和[最小脚本](from_zero.py)，再扩展到下文的完整实验。

Python 3.10+ 标准库即可运行。完整实现见 [td.py](td.py)。

## 1. 从仓库根目录运行

```bash
python TD/code/td.py
python TD/code/td.py --method mc
python TD/code/td.py --env walk --gamma 1
python -m unittest discover -s TD/code -p test_td.py -v
```

固定策略预测，不改进动作。宝箱默认均匀策略真实 V=[1.9,2,0]；随机游走 γ=1 时 V(s)=s/6。常数 α=0.02 导致随机波动。

## 2. 参数与产物

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--env` | treasure | 或 walk |
| `--method` | td | 或每次访问、常数步长 mc 对照 |
| `--episodes` | 20000 | 回合预算 |
| `--alpha` | 0.02 | 常数步长 (0,1] |
| `--gamma` | 0.9 | 折扣 [0,1] |
| `--p-cave / --p-chest` | 0.5 / 0.5 | 宝箱固定策略的山洞/宝箱概率 |
| `--max-steps` | 10000 | 回合异常保护，触发报错 |
| `--log-every` | 100 | 每多少回合记录一次 |
| `--seed` | 0 | 局部训练 RNG |
| `--output` | runs/td/环境_方法_seed种子 | 输出目录 |

若山洞概率为零，山洞没有训练覆盖，V1 不会因此自动等于解析值。walk 忽略宝箱策略参数。解析 V 来自独立方程，只用于 RMSE 核对，不参与训练更新。`max-steps` 触发时 MC 不用缺失回报，TD 已经完成的在线更新不会回滚；本环境训练不实现通用截断循环。

程序写 `config.json`、`result.json` 和 `learning.csv`。默认目录没有编码所有参数，重复运行会覆盖；比较配置时必须另设 `--output`。`runs/` 已被 Git 忽略。

## 3. 单因素实验

先跑三个种子，再只改变 α 或 γ，保留相同任务和回合预算。报告原始各种子结果，核对该固定策略的解析价值和 RMSE；改变 γ 后也要重算解析值。若改变宝箱策略概率，则评价对象也随之改变，应单独记录。不要要求单条轨迹等于期望。

[验证记录](validation.md) · [理论讲义](../README.md) · [编程教程](tutorial.md)
