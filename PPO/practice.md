# 实战：完整配送回合上的 GAE 与裁剪训练

回到三站配送：每批冻结旧动作 log probability 和旧价值，用 GAE 构造优势与价值目标，打乱小批多轮更新。

保留本章“为何引入 → 过程推导 → 总结 → 详细例题”的理论顺序，再用这里的任务完成实现。先按步骤写个人副本，再对照[完整实战代码](code/practice.py)。

## 第 0 步：任务、依赖与验收目标

本实战只需 Python 3.10+ 标准库。所有命令从仓库根目录运行。保留完整仓库：脚本复用 `Programming/delivery.py`、`Programming/practice_support.py` 与本章已有算法核心。环境与完整业务规则见[实战总路线](../Programming/practices.md)。

配送主任务状态 0/1/2 是三站，3 是终点；动作 0 保底利润 +1 并终止，动作 1 有 0.85 成功概率继续，失败 −1 终止；前两站成功奖励 −0.2，末站成功 +6 终止；γ=0.9。TRPO 实战改用单步订单情境任务，见实战总路线。

**验收目标：** 查看随机策略 J、mean_kl、inactive_fraction 和 actor_steps。裁剪不是 KL 硬约束。Critic 仍拟合固定 λ-return，不在 epoch 中重算优势。

本章默认 `--iterations 100`，单位是批次数；每批 64 回合、4 个 Actor/Critic epoch。各算法预算单位不同，默认结果不能直接作为公平性能排名。

## 第 1 步：先让数据流动

保存旧 theta 与 old_log_prob；它们属于采样快照，后续优化不允许覆盖。

先建立 `my_practice.py`，按以下导入连接环境和算法；若放在别处，按实际位置调整 ROOT。建议直接在本章 `code/` 下创建个人副本。

```python
"""配送实战：旧策略快照、GAE、裁剪多轮更新与 KL 诊断。"""
import random
from types import SimpleNamespace
from ppo import Step, sigmoid, log_probability, freeze_batch, optimize_batch
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save

```

再写数据/采样函数：

```python
def collect(env, theta, rng):
    state, episode = env.reset(), []
    for _ in range(STATES):
        action = int(rng.random() < sigmoid(theta[state]))
        ns, reward, done = env.step(action)
        episode.append(Step(state, action, reward, ns, done, False,
                            log_probability(theta[state], action), theta[state]))
        if done:
            return tuple(episode)
        state = ns
    raise RuntimeError("incomplete PPO episode")
```

运行阶段 1，先预测输出，再检查 `result.json`。随机样本可以失败，这也是环境的正常结果。

```bash
python PPO/code/practice.py --stage 1
```

## 第 2 步：实现一次可核对的计算

freeze_batch 用旧 values 只算一次 GAE；样本包含 advantage/value_target/time_weight，完整回合没有外部截断。

以下函数与完整脚本一致，不含省略号。若函数包含训练循环，先以阶段 2 只执行一轮更新；DQN 阶段 2 是 32 步预热后的一次梯度更新。

```python
def run(args):
    env, rng, shuffle_rng = Delivery(args.seed), random.Random(args.seed+1), random.Random(args.seed+2)
    theta, values, curve = [0.0]*STATES, [0.0]*STATES, []
    options = SimpleNamespace(epochs=4, critic_epochs=4, minibatch_size=32,
                              clip_epsilon=0.2, actor_lr=0.1, critic_lr=0.2, target_kl=0.02)
    result = {"stage": args.stage, "optimizer_config": vars(options)}
    if args.stage == 1:
        result["episode"] = [vars(step) for step in collect(env, theta, rng)]
        return result, curve
    for i in range(1, (1 if args.stage == 2 else args.iterations)+1):
        episodes = [collect(env, theta, rng) for _ in range(64)]
        samples = freeze_batch(episodes, values[:], GAMMA, 0.95)
        if i == 1:
            result["first_frozen_sample"] = vars(samples[0])
        theta, values, info = optimize_batch(samples, theta, values, len(episodes), options, shuffle_rng)
        if i == 1 or i % 10 == 0:
            policy = [[1-sigmoid(t), sigmoid(t)] for t in theta]
            curve.append({"batch": i, "episodes": i*64, "exact_return": exact_values(policy)[0][0],
                          "mean_kl": info["mean_kl"], "inactive_fraction": info["inactive_fraction"],
                          "actor_steps": info["actor_steps"], "early_stopped": info["early_stopped"]})
    policy = [[1-sigmoid(t), sigmoid(t)] for t in theta]
    result.update(theta=theta, values=values, policy=policy, last_update=info)
    if args.stage >= 4:
        result.update(reference_values=exact_values(policy)[0], evaluation=evaluate(policy, seed=args.seed+10000))
    return result, curve
```

```bash
python PPO/code/practice.py --stage 2
```

检查首个 target/error/direction 或规划结果。目标、旧预测、更新后参数要分开记录，不要直接跳到最终回报。

## 第 3 步：加入循环与诊断

optimize_batch 在固定数据上裁剪并优化；每个 Actor 小批后检查整批 KL，超阈值停止后续步骤，不回滚刚应用的一步。

阶段 3 执行完整预算但不做最终独立采样评价；MC/TD/Q 等解析日志仅用于核对，不参与训练目标。补上主入口后运行：

```python
if __name__ == "__main__":
    args = arguments("PPO", 100)
    save(args, *run(args))
```

```bash
python PPO/code/practice.py --stage 3 --seed 0
```

对照 `learning.csv` 检查变化：MC/TD 看固定策略误差，控制方法看策略回报，TRPO/PPO 还看策略变化诊断。若失败，先缩小到阶段 2 的一条样本或一批数据。

## 第 4 步：独立评价并保存成果

```bash
python PPO/code/practice.py --stage 4 --seed 0
python PPO/code/practice.py --stage 4 --seed 1
python PPO/code/practice.py --stage 4 --seed 2
```

默认输出 `runs/practice/PPO/seed0_stage4/`：`config.json` 保存阶段、种子和迭代预算，`result.json` 保存参数与评价；有迭代日志时写 `learning.csv`，DQN 另存 `model.pt`。学习率等固定常量见代码；自行修改时把差异写入实验笔记。重复同名配置会覆盖，要比较改动请指定 `--output runs/my_comparison/PPO`。

评价用独立随机数，`sampled_return` 是有限样本均值，`standard_error` 是均值标准误差，`exact_return` 是同一策略的模型期望。不能把一次失败路径当作策略平均表现，也不要把随机策略评价和贪心诊断混用。结果范围见[实际验证记录](../Programming/practice_validation.md)。

## 独立完成一个扩展

把 epochs 改为 20，target_kl 改为 0/0.02，比较提前停止和随机策略 J。

先记录预期、修改点、预算和三个种子结果，再展开参考。

<details>
<summary>参考方向</summary>

修改 SimpleNamespace 的两个字段；保持种子、环境预算、批大小和 Critic 预算不变，报告实际 actor_steps。

</details>

完成后应能从空文件写出数据入口和更新循环，说明每个结果字段，并定位至少一个真实错误。走完十章后，用同一配送任务比较价值路线与策略路线的采样预算及表示方式。

[返回本章](README.md) · [基础 Python 教程](code/tutorial.md) · [实战总路线](../Programming/practices.md)
