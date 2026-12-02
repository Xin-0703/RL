# 动态规划编程实验

完成基础更新后，进入[章节实战：分步代码、训练与独立评价](../practice.md)。

先完成[Python 从零分步教程](tutorial.md)和[最小脚本](from_zero.py)，再扩展到下文的完整实验。

Python 3.10+ 标准库即可运行，无需安装第三方依赖。需要保留仓库的 `MDP/code/mdp.py`：本章复用它的模型、校验、线性方程评估与有限时域规划，不建议只单独复制 `dp.py`。

动态规划使用已知模型中的全部概率结果，不做随机采样，不训练神经网络，因此不需要多种子实验。以下命令在仓库根目录执行；程序通过自身文件路径找到上一章，不依赖当前目录定位依赖。

## 1. 快速开始

```bash
python DynamicProgramming/code/dp.py
python DynamicProgramming/code/dp.py --env career
python DynamicProgramming/code/dp.py --env stochastic
python DynamicProgramming/code/dp.py --env grid
python DynamicProgramming/code/dp.py --help
```

默认 `--algorithm all` 输出：均匀策略迭代评估与线性解、VI、精确 PI、修改 PI、有限时域规划。

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--env` | `treasure` | `career`、`stochastic`、`grid` 也可选 |
| `--algorithm` | `all` | `evaluate/value/policy/modified/finite` |
| `--scheme` | `sync` | `inplace` 使用本轮已更新的值 |
| `--reverse-order` | 关闭 | 反转非终止状态的扫描顺序 |
| `--gamma` | 0.9 | 无限时域 `[0,1)`；仅 `finite` 允许 1 |
| `--tolerance` | 1e−10 | 返回值的实际贝尔曼残差容差 |
| `--max-iterations` | 100000 | 扫描/外层迭代上限，未满足标准时报错 |
| `--evaluation-sweeps` | 3 | 修改 PI 每轮部分评估扫描数 m |
| `--horizon` | 3 | 有限时域允许的动作数，非负整数 |
| `--output` | 自动 | 实验输出目录 |

参数适用范围：`scheme/order` 改变迭代评估、VI 和修改 PI 的内部评估，**不改变精确 PI 的线性求解**；有限时域始终按旧层同步计算。m 只用于修改 PI，H 只用于有限时域部分。线性方程评估不按容差迭代，但精确 PI 稳定时仍检查实际数值残差。

## 2. 复用与新增实现

| 来源 | 函数或对象 | 作用 |
| --- | --- | --- |
| MDP 章 | `Outcome`、模型校验、`make_model` 的三个旧模型 | 保证各章状态与奖励约定一致 |
| MDP 章 | `linear_evaluation`、`solve_linear` | 小型高斯消元，求当前策略 V |
| MDP 章 | `finite_horizon` | 所有剩余时间层与动作 |
| 本章 | `make_model('grid')` | 随机偏移网格模型 |
| 本章 | `one_state_backup`、`sweep` | 完整概率期望，同步/原地语义 |
| 本章 | `iterative` | 迭代策略评估 / VI，记录每轮值、变化与残差 |
| 本章 | `policy_control` | 精确 PI 或 m 轮部分评估的修改 PI |
| 本章 | `extract_and_check` | 贪心策略提取、线性评估、保守性能界 |

低层 `sweep` 是备份原语，假设模型、参数和状态顺序有效；公共求解器 `iterative`、`policy_control` 会校验这些输入。调用者给出的顺序必须恰好覆盖每个决策状态一次，不包含终点，也不能重复或遗漏。

`sweep` 返回新字典，不改调用者传入值。`inplace` 读取的是本轮内部已写入结果，与直接修改输入数组的原地实现具有相同扫描语义。

## 3. 四种模型

宝箱、随机开箱、持续型模型说明见 [MDP 实验](../../MDP/code/README.md)。γ=0.9 的理论参照：

| 模型 | 固定均匀策略 V | 最优 V | 最优动作 |
| --- | --- | --- | --- |
| 宝箱 | 起点 1.9，山洞 2 | 起点 6.2，山洞 8 | cave/chest |
| 随机开箱 | 起点 1.225，山洞 0.5 | 起点 3.5，山洞 5 | cave/chest |
| 持续型 | basic 7.25，trained 7.75 | basic 18，trained 20 | invest/work |

网格为 2×3，右上 `0,2` 为终点：

```text
0,0    0,1    terminal(0,2)
1,0    1,1    1,2
```

动作按 `up/right/down/left` 插入。意图方向概率 0.8，侧向偏移各 0.1，碰墙留原地。非终止转移奖励 −1，进入终点 +5。联合结果列表允许多个结果到同一状态，不提前合并也能正确求期望。终点无动作、V=0。

## 4. 比较更新顺序

```bash
python DynamicProgramming/code/dp.py --env treasure --algorithm value --scheme sync --output runs/dp/treasure_sync
python DynamicProgramming/code/dp.py --env treasure --algorithm value --scheme inplace --reverse-order --output runs/dp/treasure_reverse
python DynamicProgramming/code/dp.py --env grid --algorithm value --scheme sync --output runs/dp/grid_sync
python DynamicProgramming/code/dp.py --env grid --algorithm value --scheme inplace --output runs/dp/grid_inplace
python DynamicProgramming/code/dp.py --env grid --algorithm value --scheme inplace --reverse-order --output runs/dp/grid_reverse
```

宝箱逆序先更新山洞，原地只需一轮最优备份便可达到零残差；同步需要两轮。网格的实际结果见 [验证记录](validation.md)，不要先假定任何顺序总是最快。

## 5. 部分评估与有限时域

```bash
python DynamicProgramming/code/dp.py --env grid --algorithm modified --evaluation-sweeps 1 --output runs/dp/grid_m1
python DynamicProgramming/code/dp.py --env grid --algorithm modified --evaluation-sweeps 3 --output runs/dp/grid_m3
python DynamicProgramming/code/dp.py --env grid --algorithm modified --evaluation-sweeps 10 --output runs/dp/grid_m10
python DynamicProgramming/code/dp.py --env career --algorithm modified --evaluation-sweeps 1 --output runs/dp/career_m1
python DynamicProgramming/code/dp.py --env career --algorithm finite --horizon 3 --gamma 1 --output runs/dp/career_finite_gamma1
```

本实现修改 PI 先评估当前策略 m 轮，再改进，保留 V；停止检查是实际最优残差，不是只看策略是否不变。默认初始策略是每状态第一个动作：宝箱为 coin/chest，career 为 rest/work，grid 为全 up；并列固定选第一个最大值。

有限时域 JSON 的 `layers[h]` 对应还剩 h 次动作；`layers[0]` 全零、无动作。行动时剩余时间每步递减。γ=1 仅支持该有限时域入口，不能在 `all` 下绕过无限时域的折扣检查。

## 6. 输出、残差与计算量

默认目录 `runs/dp/<环境>_<算法>_<scheme>/` 已由 Git 忽略。同名运行覆盖；默认名不含顺序、γ、m、H、容差等参数，比较时务必另设 `--output`。

| 文件 | 内容 |
| --- | --- |
| `config.json` | 全部参数和实际状态顺序 |
| `result.json` | 模型、求解结果、每轮 V 与策略历史、提取策略的线性评价 |
| `iterations.csv` | 迭代/外层轮次、残差，迭代求解器另有变化量 |

`iterations.csv` 只在存在迭代历史时写入；只做有限时域时没有新 CSV。使用同目录从其他实验切换时可能留下以前的文件，应按当前 JSON 和配置阅读，推荐每配置独立目录。

对返回近似 V：`residual`/`optimal_residual` 为真实的 $\|TV-V\|$，`value_error_bound` 为其除以 $1-\gamma$。控制算法还输出 `extracted_policy_values`、`extracted_policy_residual` 和 `greedy_policy_loss_bound=2ρ/(1−γ)`。浮点残差为 0 只是该次浮点备份一致，不代表数学上的无限精度。

计数口径：

- `sweeps/state_backups/action_expectations`：迭代评估或 VI 的主扫描工作；动作期望包含实现实际遍历的全部合法动作，即使该动作在固定策略中概率为零。
- `evaluation_sweeps/evaluation_state_backups/evaluation_action_expectations`：修改 PI 的部分评估扫描。
- `linear_solves`：精确 PI 主循环线性评估次数；修改 PI 为零。
- `improvement_passes`：控制算法的贪心改进次数。
- `diagnostic_residual_checks`：额外整模型残差检查次数。

残差检查、改进遍历、最后提取策略后的线性核对与主扫描是额外工作，**不能把主扫描计数视为总运算数**。PI 报告零评估扫描并不意味着它没有计算代价，而是代价来自线性求解。

程序保留每轮完整 V（迭代 O(KN) 日志空间），为教学核对服务；大模型通常应减少记录。没有断点续算入口。高斯消元是小型教学求解器，不用于大型或病态系统的工程数值计算。

## 7. 测试与报告

```bash
python -m unittest discover -s DynamicProgramming/code -p test_dp.py -v
python -m unittest discover -s MDP/code -p test_mdp.py -v
```

新增测试覆盖手算轮次、同步/原地顺序、终止值、随机期望、残差与变化量、修改 PI 早停反例、精度界、γ和并列规则、有限时域、上限失败、输入不变和计数。网格还枚举全部 $4^5=1024$ 个确定性策略，用线性评估核对最优值；无需随机训练来猜答案。

报告请写清模型、求解目标、初始条件、γ、顺序、停止标准、计算量口径、提取策略与价值，不以外层次数单独断言性能。

[实测记录](validation.md) · [返回讲义](../README.md) · [练习](../exercises.md) · [答案](../answers.md)
