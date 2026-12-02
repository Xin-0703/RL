# 实战：用神经网络学习配送动作价值

用三维状态独热向量训练非线性 Q 网络。真正从环境收集随机经验，建立回放池，更新在线网络并定期同步目标网络。

保留本章“为何引入 → 过程推导 → 总结 → 详细例题”的理论顺序，再用这里的任务完成实现。先按步骤写个人副本，再对照[完整实战代码](code/practice.py)。

## 第 0 步：任务、依赖与验收目标

本实战需要 NumPy、PyTorch，安装见 [DQN 依赖](../DQN/code/README.md)。所有命令从仓库根目录运行。保留完整仓库：脚本复用 `Programming/delivery.py`、`Programming/practice_support.py` 与本章已有算法核心。环境与完整业务规则见[实战总路线](../Programming/practices.md)。

配送主任务状态 0/1/2 是三站，3 是终点；动作 0 保底利润 +1 并终止，动作 1 有 0.85 成功概率继续，失败 −1 终止；前两站成功奖励 −0.2，末站成功 +6 终止；γ=0.9。TRPO 实战改用单步订单情境任务，见实战总路线。

**验收目标：** 独立贪心评价应全选继续，解析策略 J=2.33206375；网络 Q 不必精确等于表格真值。保存 model.pt 并记录 last_loss、replay_size、updates。

本章默认 `--iterations 8000`，单位是环境交互步数；阶段 2 固定 32 步形成一个 batch。各算法预算单位不同，默认结果不能直接作为公平性能排名。

## 第 1 步：先让数据流动

状态 0/1/2 编码为长度 3 的独热向量；终点 3 编码为全零，终止掩码保证不计后续价值。

先建立 `my_practice.py`，按以下导入连接环境和算法；若放在别处，按实际位置调整 ROOT。建议直接在本章 `code/` 下创建个人副本。

```python
"""配送实战：在线交互、经验回放、非线性 Q 网络与独立评价。"""
import random
import torch
from train import QNetwork, ReplayBuffer, Config, optimize, select_action
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save

```

再写数据/采样函数：

```python
def observation(state):
    return [float(state == i) for i in range(STATES)]
```

运行阶段 1，先预测输出，再检查 `result.json`。随机样本可以失败，这也是环境的正常结果。

```bash
python DQN/code/practice.py --stage 1
```

## 第 2 步：实现一次可核对的计算

阶段 2 收集 32 步得到一个 batch，只反传一次；prediction 和 target 均为 [B]。先看优化损失，不要求一次更新学会路线。

以下函数与完整脚本一致，不含省略号。若函数包含训练循环，先以阶段 2 只执行一轮更新；DQN 阶段 2 是 32 步预热后的一次梯度更新。

```python
def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    env, rng = Delivery(args.seed), random.Random(args.seed+1)
    online, target = QNetwork(STATES, 2), QNetwork(STATES, 2)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=0.001)
    replay = ReplayBuffer(5000, args.seed+2)
    config = Config(gamma=GAMMA, batch_size=32)
    result, curve = {"stage": args.stage}, []
    if args.stage == 1:
        result["observation"] = observation(0)
        result["transition"] = [0, 1, *env.step(1)]
        return result, curve
    state, updates, total_steps, last_loss = env.reset(), 0, 0, None
    # 第 2 阶段只收集一个 batch 并反传一次；第 3/4 阶段持续交互。
    steps = config.batch_size if args.stage == 2 else args.iterations
    for step in range(1, steps+1):
        epsilon = max(0.1, 1.0-step/4000)
        action = select_action(online, observation(state), epsilon, 2, rng)
        ns, reward, done = env.step(action)
        replay.add(observation(state), action, reward, observation(ns), done)
        if len(replay) >= config.batch_size:
            last_loss = optimize(online, target, optimizer, replay, config)
            updates += 1
            if updates % 100 == 0:
                target.load_state_dict(online.state_dict())
        state = env.reset() if done else ns
        total_steps = step
        if step == config.batch_size or step % 250 == 0:
            q, policy = network_policy(online)
            curve.append({"environment_steps": step, "updates": updates, "loss": last_loss,
                          "epsilon": epsilon, "exact_greedy_return": exact_values(policy)[0][0]})
    q, policy = network_policy(online)
    result.update(q=q, policy=policy, environment_steps=total_steps, updates=updates,
                  replay_size=len(replay), last_loss=last_loss)
    if args.stage >= 4:
        result.update(reference_q=exact_values()[1], evaluation=evaluate(policy, seed=args.seed+10000))
        args.output.mkdir(parents=True, exist_ok=True)
        torch.save(online.state_dict(), args.output / "model.pt")
    return result, curve
```

```bash
python DQN/code/practice.py --stage 2
```

检查首个 target/error/direction 或规划结果。目标、旧预测、更新后参数要分开记录，不要直接跳到最终回报。

## 第 3 步：加入循环与诊断

正式循环中 ε 从接近 1 下降到 0.1；每步采样回放并反传，每 100 次梯度更新同步。环境步和梯度更新次数分开计数。

补齐连接主入口所需的函数（与完整脚本一致）：

```python
def network_policy(online):
    with torch.no_grad():
        q = online(torch.eye(STATES)).tolist()
    actions = [max(range(2), key=lambda a: row[a]) for row in q]
    return q, [[float(a == best) for a in (0, 1)] for best in actions]
```

阶段 3 执行完整预算但不做最终独立采样评价；MC/TD/Q 等解析日志仅用于核对，不参与训练目标。补上主入口后运行：

```python
if __name__ == "__main__":
    args = arguments("DQN", 8000)
    save(args, *run(args))
```

```bash
python DQN/code/practice.py --stage 3 --seed 0
```

对照 `learning.csv` 检查变化：MC/TD 看固定策略误差，控制方法看策略回报，TRPO/PPO 还看策略变化诊断。若失败，先缩小到阶段 2 的一条样本或一批数据。

## 第 4 步：独立评价并保存成果

```bash
python DQN/code/practice.py --stage 4 --seed 0
python DQN/code/practice.py --stage 4 --seed 1
python DQN/code/practice.py --stage 4 --seed 2
```

默认输出 `runs/practice/DQN/seed0_stage4/`：`config.json` 保存阶段、种子和迭代预算，`result.json` 保存参数与评价；有迭代日志时写 `learning.csv`，DQN 另存 `model.pt`。学习率等固定常量见代码；自行修改时把差异写入实验笔记。重复同名配置会覆盖，要比较改动请指定 `--output runs/my_comparison/DQN`。

评价用独立随机数，`sampled_return` 是有限样本均值，`standard_error` 是均值标准误差，`exact_return` 是同一策略的模型期望。不能把一次失败路径当作策略平均表现，也不要把随机策略评价和贪心诊断混用。结果范围见[实际验证记录](../Programming/practice_validation.md)。

## 独立完成一个扩展

把目标同步间隔从 100 改为 1 或 500，其他预算不变，比较三种子的损失和动作。

先记录预期、修改点、预算和三个种子结果，再展开参考。

<details>
<summary>参考方向</summary>

改 updates%100 的常量；不能只凭单个末次 loss 下结论，比较 learning.csv 和策略回报。

</details>

完成后应能从空文件写出数据入口和更新循环，说明每个结果字段，并定位至少一个真实错误。策略梯度改为直接输出动作概率，不再对 Q 取最大动作。

[返回本章](README.md) · [基础 Python 教程](code/tutorial.md) · [实战总路线](../Programming/practices.md)
