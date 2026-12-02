# 实战：从配送记录估计固定策略收益

假设机器人只能执行动作并看到结果。固定均匀策略，积累完整配送回合，用首次访问回报均值评价每站。

保留本章“为何引入 → 过程推导 → 总结 → 详细例题”的理论顺序，再用这里的任务完成实现。先按步骤写个人副本，再对照[完整实战代码](code/practice.py)。

## 第 0 步：任务、依赖与验收目标

本实战只需 Python 3.10+ 标准库。所有命令从仓库根目录运行。保留完整仓库：脚本复用 `Programming/delivery.py`、`Programming/practice_support.py` 与本章已有算法核心。环境与完整业务规则见[实战总路线](../Programming/practices.md)。

配送主任务状态 0/1/2 是三站，3 是终点；动作 0 保底利润 +1 并终止，动作 1 有 0.85 成功概率继续，失败 −1 终止；前两站成功奖励 −0.2，末站成功 +6 终止；γ=0.9。TRPO 实战改用单步订单情境任务，见实战总路线。

**验收目标：** 均匀策略解析 V=[0.90531109375,1.4779375,2.975,0]；末站到达少，比较 counts 与估计误差，不能要求三站精度相同。

本章默认 `--iterations 20000`，单位是完整回合数。各算法预算单位不同，默认结果不能直接作为公平性能排名。

## 第 1 步：先让数据流动

一次 collect 必须采到自然终止，返回 (state,action,reward) 列表。循环上限是任务最多三步的断言保护。

先建立 `my_practice.py`，按以下导入连接环境和算法；若放在别处，按实际位置调整 ROOT。建议直接在本章 `code/` 下创建个人副本。

```python
"""配送实战：完整回合首次访问 MC 预测。"""
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save

```

再写数据/采样函数：

```python
def collect(env, rng):
    state, trajectory = env.reset(), []
    for _ in range(STATES):
        action = rng.randrange(2)  # 固定均匀策略，不优化动作。
        ns, reward, done = env.step(action)
        trajectory.append((state, action, reward))
        if done:
            return trajectory
        state = ns
    raise RuntimeError("incomplete MC episode")
```

运行阶段 1，先预测输出，再检查 `result.json`。随机样本可以失败，这也是环境的正常结果。

```bash
python MonteCarlo/code/practice.py --stage 1
```

## 第 2 步：实现一次可核对的计算

先倒序生成每个时刻的回报，再正序判定首次访问；这里路线无环，但实现仍保留 seen，便于扩展。

以下函数与完整脚本一致，不含省略号。若函数包含训练循环，先以阶段 2 只执行一轮更新；DQN 阶段 2 是 32 步预热后的一次梯度更新。

```python
def update(trajectory, values, counts):
    returns, tail = [0.0] * len(trajectory), 0.0
    for t in reversed(range(len(trajectory))):
        tail = trajectory[t][2] + GAMMA * tail
        returns[t] = tail
    seen = set()
    for (state, _, _), total in zip(trajectory, returns):
        if state not in seen:
            seen.add(state)
            counts[state] += 1
            values[state] += (total - values[state]) / counts[state]
    return returns
```

```bash
python MonteCarlo/code/practice.py --stage 2
```

检查首个 target/error/direction 或规划结果。目标、旧预测、更新后参数要分开记录，不要直接跳到最终回报。

## 第 3 步：加入循环与诊断

每个状态有自己的 counts。训练仅调用环境 step；解析值只用于日志 RMSE，不进入更新目标。

补上完整计算/训练函数：

```python
def run(args):
    env, rng = Delivery(args.seed), random.Random(args.seed + 1)
    values, counts, curve = [0.0]*4, [0]*4, []
    first = collect(env, rng)
    result = {"stage": args.stage, "first_episode": first}
    if args.stage == 1:
        return result, curve
    reference = exact_values([[0.5, 0.5]]*STATES)[0]
    for i in range(1, (1 if args.stage == 2 else args.iterations) + 1):
        trajectory = first if i == 1 else collect(env, rng)
        totals = update(trajectory, values, counts)
        if i == 1:
            result["first_returns"] = totals
        if i == 1 or i % 100 == 0:
            curve.append({"episode": i, "v0": values[0],
                          "rmse": (sum((values[s]-reference[s])**2 for s in range(STATES))/STATES)**0.5})
    result.update(values=values, counts=counts)
    if args.stage >= 4:
        result.update(reference=reference, evaluation=evaluate([[0.5, 0.5]]*STATES, seed=args.seed+10000))
    return result, curve
```

阶段 3 执行完整预算但不做最终独立采样评价；MC/TD/Q 等解析日志仅用于核对，不参与训练目标。补上主入口后运行：

```python
if __name__ == "__main__":
    args = arguments("MonteCarlo", 20000)
    save(args, *run(args))
```

```bash
python MonteCarlo/code/practice.py --stage 3 --seed 0
```

对照 `learning.csv` 检查变化：MC/TD 看固定策略误差，控制方法看策略回报，TRPO/PPO 还看策略变化诊断。若失败，先缩小到阶段 2 的一条样本或一批数据。

## 第 4 步：独立评价并保存成果

```bash
python MonteCarlo/code/practice.py --stage 4 --seed 0
python MonteCarlo/code/practice.py --stage 4 --seed 1
python MonteCarlo/code/practice.py --stage 4 --seed 2
```

默认输出 `runs/practice/MonteCarlo/seed0_stage4/`：`config.json` 保存阶段、种子和迭代预算，`result.json` 保存参数与评价；有迭代日志时写 `learning.csv`，DQN 另存 `model.pt`。学习率等固定常量见代码；自行修改时把差异写入实验笔记。重复同名配置会覆盖，要比较改动请指定 `--output runs/my_comparison/MonteCarlo`。

评价用独立随机数，`sampled_return` 是有限样本均值，`standard_error` 是均值标准误差，`exact_return` 是同一策略的模型期望。不能把一次失败路径当作策略平均表现，也不要把随机策略评价和贪心诊断混用。结果范围见[实际验证记录](../Programming/practice_validation.md)。

## 独立完成一个扩展

统计各站回报平方和，估计每站样本均值标准误差。

先记录预期、修改点、预算和三个种子结果，再展开参考。

<details>
<summary>参考方向</summary>

为每站保存 sum_g、sum_g2、n；n>1 时 SE=sqrt((sum_g2-sum_g**2/n)/(n-1)/n)。这里每回合每站最多访问一次，回合间固定策略独立。

</details>

完成后应能从空文件写出数据入口和更新循环，说明每个结果字段，并定位至少一个真实错误。TD 将不等完整回合，观察一步就更新。

[返回本章](README.md) · [基础 Python 教程](code/tutorial.md) · [实战总路线](../Programming/practices.md)
