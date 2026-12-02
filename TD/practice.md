# 实战：每到一站就在线更新价值

沿用 MC 的均匀策略与配送环境，保持评价对象不变，只把完整回报替换成一步奖励与下一站旧价值。

保留本章“为何引入 → 过程推导 → 总结 → 详细例题”的理论顺序，再用这里的任务完成实现。先按步骤写个人副本，再对照[完整实战代码](code/practice.py)。

## 第 0 步：任务、依赖与验收目标

本实战只需 Python 3.10+ 标准库。所有命令从仓库根目录运行。保留完整仓库：脚本复用 `Programming/delivery.py`、`Programming/practice_support.py` 与本章已有算法核心。环境与完整业务规则见[实战总路线](../Programming/practices.md)。

配送主任务状态 0/1/2 是三站，3 是终点；动作 0 保底利润 +1 并终止，动作 1 有 0.85 成功概率继续，失败 −1 终止；前两站成功奖励 −0.2，末站成功 +6 终止；γ=0.9。TRPO 实战改用单步订单情境任务，见实战总路线。

**验收目标：** 仍应接近固定均匀策略 V，不应接近 DP 最优 V。日志 rmse 和 values 一起看；1/N 步长与原教程常数步长实验不同。

本章默认 `--iterations 30000`，单位是完整回合数。各算法预算单位不同，默认结果不能直接作为公平性能排名。

## 第 1 步：先让数据流动

先读取阶段 1 分支：reset 后执行一个动作，检查 next_state、reward、terminated。

先建立 `my_practice.py`，按以下导入连接环境和算法；若放在别处，按实际位置调整 ROOT。建议直接在本章 `code/` 下创建个人副本。

```python
"""配送实战：固定均匀策略，每步在线 TD(0) 预测。"""
import random
from td import td_update
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save

```

再写数据/采样函数：

```python
env = Delivery(seed=0)
state = env.reset()
next_state, reward, terminated = env.step(1)
print(state, next_state, reward, terminated)
```

运行阶段 1，先预测输出，再检查 `result.json`。随机样本可以失败，这也是环境的正常结果。

```bash
python TD/code/practice.py --stage 1
```

## 第 2 步：实现一次可核对的计算

训练内先递增 counts[state]，再使用 alpha=1/N；td_update 先形成旧目标和误差，再写回一个状态。

以下函数与完整脚本一致，不含省略号。若函数包含训练循环，先以阶段 2 只执行一轮更新；DQN 阶段 2 是 32 步预热后的一次梯度更新。

```python
def run(args):
    env, rng = Delivery(args.seed), random.Random(args.seed + 1)
    values, counts, curve = [0.0]*4, [0]*4, []
    result = {"stage": args.stage}
    if args.stage == 1:
        state = env.reset()
        result["transition"] = [state, 1, *env.step(1)]
        return result, curve
    reference = exact_values([[0.5, 0.5]]*STATES)[0]
    for i in range(1, (1 if args.stage == 2 else args.iterations) + 1):
        state = env.reset()
        for t in range(STATES):
            action = rng.randrange(2)
            ns, reward, done = env.step(action)
            counts[state] += 1
            alpha = 1 / counts[state]
            target, error = td_update(values, state, reward, ns, done, GAMMA, alpha)
            if i == 1 and t == 0:
                result["first_update"] = {"state": state, "reward": reward,
                                          "target": target, "error": error, "alpha": alpha}
            if done:
                break
            state = ns
        if i == 1 or i % 100 == 0:
            curve.append({"episode": i, "v0": values[0],
                          "rmse": (sum((values[s]-reference[s])**2 for s in range(STATES))/STATES)**0.5})
    result.update(values=values, counts=counts)
    if args.stage >= 4:
        result.update(reference=reference, evaluation=evaluate([[0.5, 0.5]]*STATES, seed=args.seed+10000))
    return result, curve
```

```bash
python TD/code/practice.py --stage 2
```

检查首个 target/error/direction 或规划结果。目标、旧预测、更新后参数要分开记录，不要直接跳到最终回报。

## 第 3 步：加入循环与诊断

每一步立即更新；终止时不自举，非终止才读取下一站值。下一回合才能继续传播这次学到的价值。

阶段 3 执行完整预算但不做最终独立采样评价；MC/TD/Q 等解析日志仅用于核对，不参与训练目标。补上主入口后运行：

```python
if __name__ == "__main__":
    args = arguments("TD", 30000)
    save(args, *run(args))
```

```bash
python TD/code/practice.py --stage 3 --seed 0
```

对照 `learning.csv` 检查变化：MC/TD 看固定策略误差，控制方法看策略回报，TRPO/PPO 还看策略变化诊断。若失败，先缩小到阶段 2 的一条样本或一批数据。

## 第 4 步：独立评价并保存成果

```bash
python TD/code/practice.py --stage 4 --seed 0
python TD/code/practice.py --stage 4 --seed 1
python TD/code/practice.py --stage 4 --seed 2
```

默认输出 `runs/practice/TD/seed0_stage4/`：`config.json` 保存阶段、种子和迭代预算，`result.json` 保存参数与评价；有迭代日志时写 `learning.csv`，DQN 另存 `model.pt`。学习率等固定常量见代码；自行修改时把差异写入实验笔记。重复同名配置会覆盖，要比较改动请指定 `--output runs/my_comparison/TD`。

评价用独立随机数，`sampled_return` 是有限样本均值，`standard_error` 是均值标准误差，`exact_return` 是同一策略的模型期望。不能把一次失败路径当作策略平均表现，也不要把随机策略评价和贪心诊断混用。结果范围见[实际验证记录](../Programming/practice_validation.md)。

## 独立完成一个扩展

加入常数 alpha=0.05 分支，固定三个种子比较末次 RMSE 与曲线。

先记录预期、修改点、预算和三个种子结果，再展开参考。

<details>
<summary>参考方向</summary>

只替换 alpha=1/counts[state]，不改变动作选择；常数步长误差通常持续波动，不能按一个末次值证明谁更好。

</details>

完成后应能从空文件写出数据入口和更新循环，说明每个结果字段，并定位至少一个真实错误。Q-learning 改为学习最优动作价值，让机器人决定下一步。

[返回本章](README.md) · [基础 Python 教程](code/tutorial.md) · [实战总路线](../Programming/practices.md)
