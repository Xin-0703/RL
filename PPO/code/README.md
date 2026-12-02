# PPO-Clip 编程实验

完成基础更新后，进入[章节实战：分步代码、训练与独立评价](../practice.md)。

先完成[Python 从零分步教程](tutorial.md)和[最小脚本](from_zero.py)，再扩展到下文的完整实验。

Python 3.10+ 标准库即可运行，无第三方依赖。所有命令从仓库根目录执行。

## 1. 先复现默认配置

```bash
python PPO/code/ppo.py
python PPO/code/ppo.py --env bandit
python PPO/code/ppo.py --gamma 0.3
python -m unittest discover -s PPO/code -p test_ppo.py -v
```

宝箱沿用前章：起点动作 0 为金币 +3 终止，动作 1 为山洞 −1；山洞动作 0 为宝箱 +8，动作 1 为陷阱 −4，均终止。随机 bandit 的动作 0/1 分别以 0.2/0.8 概率得 1，否则得 0。

默认应主要选择“山洞 → 宝箱”，随机策略 J 接近但略低于 6.2；贪心诊断达到 6.2。γ=0.3 时金币最优，J 应接近 3。bandit 的最优期望为 0.8，即使贪心动作正确，有限次评价也有随机波动。

## 2. 参数与范围

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--env` | `treasure` | 或 `bandit` |
| `--episodes` | 4000 | 环境交互回合预算 |
| `--batch-size` | 64 | 冻结 Actor/Critic 采样的完整回合数 |
| `--minibatch-size` | 32 | 优化小批的经验条数，末小批可更少 |
| `--epochs` | 6 | 每批最大 Actor 遍历轮数 |
| `--critic-epochs` | 6 | 固定目标的 Critic 遍历轮数 |
| `--actor-lr` | 0.1 | 普通 SGD 上升步长 |
| `--critic-lr` | 0.2 | 普通 SGD 价值拟合步长 |
| `--gamma` | 0.9 | 有限回合折扣 `[0,1]` |
| `--gae-lambda` | 0.95 | GAE λ，`[0,1]` |
| `--clip-epsilon` | 0.2 | 裁剪宽度，`(0,1)` |
| `--target-kl` | 0.02 | 更新后 KL 停止阈值；0 关闭 |
| `--seed` | 0 | 训练采样种子 |
| `--eval-episodes` | 5000 | 每种独立评价的回合数 |
| `--output` | 自动 | 输出目录 |

默认输出 `runs/ppo/<环境>_seed<种子>_gamma<折扣>/`，已被 `.gitignore` 忽略。同名运行覆盖文件；比较学习率、ε、epoch 等时请使用不同 `--output`。

本章实现表格二元策略：每状态一个参数 θ，动作 1 概率为 sigmoid(θ)，动作 0 为 1−p；Critic 使用独立 V 表。没有神经网络、Adam、优势标准化、熵奖励、价值裁剪、梯度裁剪、经验回放或连续动作分布。它实现采样版 PPO-Clip 的核心流程，侧重与公式逐项对应。

## 3. 公式到代码

| 函数 | 对应数学与时序 |
| --- | --- |
| `sample_episode` | 整批冻结采样，保存旧 θ 和所选动作旧 log probability |
| `gae` | 旧价值下的 TD 残差和反向 GAE，终止与截断分开 |
| `freeze_batch` | 固定优势、λ-return 目标、γ^t 权重 |
| `clipped_term` | 单样本 min 目标与对新 log probability 的导数 |
| `actor_direction` | rA(a−p) 或平台 0；均匀小批缩放 N/(Bm) |
| `critic_direction` | 当前 V 对固定目标的平方误差方向 |
| `optimize_batch` | 多 epoch、打乱小批；KL 越阈值停止后续 Actor 步 |
| `diagnostics` | 完整二元动作分布的旧到新 KL、越界比例与平台比例 |
| `analytic_values` | 只用于诊断，解析模型不参与训练更新 |
| `evaluate` | 用独立 RNG 评价原随机策略和贪心策略 |

Actor 延续 PG/AC 的完整回合起点折扣约定：全批用 `sum(gamma**t * term)/B`；小批用 `N/(B*m)` 缩放。Critic 对经验条数平均平方损失，不乘 γ^t。因此这里学习率不能直接与按 rollout 步平均的其他 PPO 代码比较。

每个 Actor 小批更新后都在整批旧状态上检查 KL。它的状态权重为 γ^t 并除以权重和；是访问到的决策状态上的加权平均，不能直接与包含吸收状态质量的理论折扣分布预算等同。`target-kl` 为操作性停止阈值，不是严格信赖域预算；代码不回滚越阈值的那一步。

Actor 完成后独立 Critic 继续拟合固定目标，直到它自己的 epoch 结束；不会因此重新计算优势。采样 RNG 与打乱 RNG 分开，随机/贪心评价种子为训练种子+10000/+20000，不改变训练过程。

两个训练环境最多两步自然终止，不存在实际采样截断；`gae` 的截断自举与片段边界通过合成样本测试。若扩展 Gymnasium 等环境，需要额外实现最后观测、自动 reset 和 rollout 存储逻辑，不能直接假定现有采样循环通用。

## 4. 观察哪些输出？

| 文件/字段 | 含义 |
| --- | --- |
| `config.json` | 完整实验配置 |
| `result.json` | 参数、动作概率、Critic、解析当前策略价值、随机评价与贪心诊断 |
| `learning.csv` → `analytic_objective` | 每批更新后同一策略的精确 J，仅诊断 |
| `mean_kl` | 最后应用策略到本批旧策略的完整分布 KL |
| `surrogate` | 最终裁剪目标，使用冻结旧数据 |
| `clip_fraction` | 样本比率落在 `[1−ε,1+ε]` 之外的比例，按条数平均 |
| `inactive_fraction` | 由优势符号和比率共同判断的平台样本比例，按条数平均 |
| `actor_steps` | 实际应用的 Actor 小批更新次数 |
| `actor_epochs_started` | 已开始的 Actor epoch 数，最后一轮可能提前结束 |
| `early_stopped` | 是否因 KL 阈值停止后续 Actor 步 |
| `critic_loss` | 本轮拟合后对固定目标的经验条数平均损失 |

随机策略是主要评价对象；贪心策略是另一个策略，不要替换报告。标准差使用总体标准差口径。Critic 随当前策略学习且有采样误差，不必恰等于解析 V。

## 5. 多种子与一次只改一个因素

```powershell
foreach ($seed in 0..2) {
    foreach ($envName in @('treasure', 'bandit')) {
        python PPO/code/ppo.py --env $envName --seed $seed
    }
}
python PPO/code/ppo.py --epochs 1 --output runs/ppo/epochs1
python PPO/code/ppo.py --clip-epsilon 0.1 --output runs/ppo/clip01
python PPO/code/ppo.py --target-kl 0 --output runs/ppo/no_kl_stop
python PPO/code/ppo.py --gae-lambda 1 --output runs/ppo/lambda1
```

相同回合预算下，epoch 更多意味着优化次数更多，因此不是相同计算预算。比较 ε 时同时观察 KL、平台比例与 J；ε 小不自动保证 KL 更小或结果更好。比较 λ 时注意 bias/variance 与 Critic 精度，不能只看一次损失。

极端学习率可在第一次梯度步就产生大 KL，参见[例题 4](../README.md#example-4)。默认小步、多种子结果仅验证玩具任务，不构成一般 PPO 收敛保证。

[讲义](../README.md) · [实测记录](validation.md) · [课后练习](../exercises.md)
