# 实战：让价值评价跟上策略更新

冻结一批策略和 Critic，以同一旧 TD 误差计算 Actor/Critic 两个方向。重点观察慢速策略与快速价值学习之间的配合。

保留本章“为何引入 → 过程推导 → 总结 → 详细例题”的理论顺序，再用这里的任务完成实现。先按步骤写个人副本，再对照[完整实战代码](code/practice.py)。

## 第 0 步：任务、依赖与验收目标

本实战只需 Python 3.10+ 标准库。所有命令从仓库根目录运行。保留完整仓库：脚本复用 `Programming/delivery.py`、`Programming/practice_support.py` 与本章已有算法核心。环境与完整业务规则见[实战总路线](../Programming/practices.md)。

配送主任务状态 0/1/2 是三站，3 是终点；动作 0 保底利润 +1 并终止，动作 1 有 0.85 成功概率继续，失败 −1 终止；前两站成功奖励 −0.2，末站成功 +6 终止；γ=0.9。TRPO 实战改用单步订单情境任务，见实战总路线。

**验收目标：** 除了 J，还看 critic_rmse：参照值必须是当前随机策略的 Vπ，不能让 Critic 拟合 V*。默认有限预算仍有估值与采样误差。

本章默认 `--iterations 800`，单位是批次数；每批 64 个完整回合。各算法预算单位不同，默认结果不能直接作为公平性能排名。

## 第 1 步：先让数据流动

保存 state/action/reward/next_state/terminated 和旧概率；next_state=3 的终点不需要 Critic 元素。

先建立 `my_practice.py`，按以下导入连接环境和算法；若放在别处，按实际位置调整 ROOT。建议直接在本章 `code/` 下创建个人副本。

```python
"""配送实战：同一批旧 TD 误差协作更新 Actor 与 Critic。"""
import random
from actor_critic import Step, softmax, batch_directions, apply_updates
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save

```

再写数据/采样函数：

```python
def collect(env, logits, rng):
    state, episode = env.reset(), []
    for _ in range(STATES):
        probabilities = softmax(logits[state])
        action = sample_action(probabilities, rng)
        ns, reward, done = env.step(action)
        episode.append(Step(state, action, reward, ns, done, False, tuple(probabilities)))
        if done:
            return episode
        state = ns
    raise RuntimeError("incomplete actor-critic episode")
```

运行阶段 1，先预测输出，再检查 `result.json`。随机样本可以失败，这也是环境的正常结果。

```bash
python ActorCritic/code/practice.py --stage 1
```

## 第 2 步：实现一次可核对的计算

batch_directions 只算方向；apply_updates 再集中应用，避免先改 Critic 后重算本次 Actor 优势。

以下函数与完整脚本一致，不含省略号。若函数包含训练循环，先以阶段 2 只执行一轮更新；DQN 阶段 2 是 32 步预热后的一次梯度更新。

```python
def run(args):
    env, rng = Delivery(args.seed), random.Random(args.seed+1)
    logits, values, curve = [[0.0, 0.0] for _ in range(STATES)], [0.0]*STATES, []
    result = {"stage": args.stage}
    if args.stage == 1:
        result["episode"] = [vars(step) for step in collect(env, logits, rng)]
        return result, curve
    for i in range(1, (1 if args.stage == 2 else args.iterations)+1):
        batch = [collect(env, logits, rng) for _ in range(64)]
        actor, critic, actor_loss, critic_loss = batch_directions(batch, values, GAMMA, "td0")
        logits, values = apply_updates(logits, values, actor, critic, 0.02, 0.5)
        if i == 1:
            result["first_direction"] = {"actor": actor, "critic": critic}
        if i == 1 or i % 10 == 0:
            policy = [softmax(row) for row in logits]
            reference = exact_values(policy)[0]
            curve.append({"batch": i, "episodes": i*64, "exact_return": reference[0],
                          "critic_rmse": (sum((values[s]-reference[s])**2 for s in range(STATES))/STATES)**0.5,
                          "actor_loss": actor_loss, "critic_loss": critic_loss})
    policy = [softmax(row) for row in logits]
    result.update(logits=logits, values=values, policy=policy)
    if args.stage >= 4:
        result.update(reference_values=exact_values(policy)[0], evaluation=evaluate(policy, seed=args.seed+10000))
    return result, curve
```

```bash
python ActorCritic/code/practice.py --stage 2
```

检查首个 target/error/direction 或规划结果。目标、旧预测、更新后参数要分开记录，不要直接跳到最终回报。

## 第 3 步：加入循环与诊断

默认 actor_lr=0.02、critic_lr=0.5。Critic 更快追踪当前策略，减少早期估值偏差使 Actor 急于接受保底。

阶段 3 执行完整预算但不做最终独立采样评价；MC/TD/Q 等解析日志仅用于核对，不参与训练目标。补上主入口后运行：

```python
if __name__ == "__main__":
    args = arguments("ActorCritic", 800)
    save(args, *run(args))
```

```bash
python ActorCritic/code/practice.py --stage 3 --seed 0
```

对照 `learning.csv` 检查变化：MC/TD 看固定策略误差，控制方法看策略回报，TRPO/PPO 还看策略变化诊断。若失败，先缩小到阶段 2 的一条样本或一批数据。

## 第 4 步：独立评价并保存成果

```bash
python ActorCritic/code/practice.py --stage 4 --seed 0
python ActorCritic/code/practice.py --stage 4 --seed 1
python ActorCritic/code/practice.py --stage 4 --seed 2
```

默认输出 `runs/practice/ActorCritic/seed0_stage4/`：`config.json` 保存阶段、种子和迭代预算，`result.json` 保存参数与评价；有迭代日志时写 `learning.csv`，DQN 另存 `model.pt`。学习率等固定常量见代码；自行修改时把差异写入实验笔记。重复同名配置会覆盖，要比较改动请指定 `--output runs/my_comparison/ActorCritic`。

评价用独立随机数，`sampled_return` 是有限样本均值，`standard_error` 是均值标准误差，`exact_return` 是同一策略的模型期望。不能把一次失败路径当作策略平均表现，也不要把随机策略评价和贪心诊断混用。结果范围见[实际验证记录](../Programming/practice_validation.md)。

## 独立完成一个扩展

改为 actor_lr=0.1、critic_lr=0.2，400 批，复现过早偏向保底的现象。

先记录预期、修改点、预算和三个种子结果，再展开参考。

<details>
<summary>参考方向</summary>

修改 apply_updates 的两个学习率并传 --iterations 400；查看起点保底概率、末站到达率和价值误差。该现象依赖种子，不能泛化为必然失败。

</details>

完成后应能从空文件写出数据入口和更新循环，说明每个结果字段，并定位至少一个真实错误。TRPO 进一步显式限制策略分布的一步变化。

[返回本章](README.md) · [基础 Python 教程](code/tutorial.md) · [实战总路线](../Programming/practices.md)
