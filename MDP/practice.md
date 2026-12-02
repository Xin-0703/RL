# 实战：给配送任务建立 MDP

把“接保底订单”与“继续配送”分成两个动作；从业务规则写出每个结果的概率、奖励、终止标志。先描述问题，再评价固定均匀策略。

保留本章“为何引入 → 过程推导 → 总结 → 详细例题”的理论顺序，再用这里的任务完成实现。先按步骤写个人副本，再对照[完整实战代码](code/practice.py)。

## 第 0 步：任务、依赖与验收目标

本实战只需 Python 3.10+ 标准库。所有命令从仓库根目录运行。保留完整仓库：脚本复用 `Programming/delivery.py`、`Programming/practice_support.py` 与本章已有算法核心。环境与完整业务规则见[实战总路线](../Programming/practices.md)。

配送主任务状态 0/1/2 是三站，3 是终点；动作 0 保底利润 +1 并终止，动作 1 有 0.85 成功概率继续，失败 −1 终止；前两站成功奖励 −0.2，末站成功 +6 终止；γ=0.9。TRPO 实战改用单步订单情境任务，见实战总路线。

**验收目标：** 均匀策略 V=[0.90531109375,1.4779375,2.975,0]。起点值低于保底的 1：这是策略差，不是环境没有更好路线。

本章默认 `--iterations 1`，单位是一次模型评估；iterations 不改变计算。各算法预算单位不同，默认结果不能直接作为公平性能排名。

## 第 1 步：先让数据流动

用嵌套字典存 state → action → outcomes。终点 3 保留空字典，避免把结束后仍能行动写进模型。

先建立 `my_practice.py`，按以下导入连接环境和算法；若放在别处，按实际位置调整 ROOT。建议直接在本章 `code/` 下创建个人副本。

```python
"""配送实战：从状态动作表到固定策略的精确价值。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save

```

再写数据/采样函数：

```python
def build_model():
    # 明确加入终点，但终点没有可执行动作。
    return {s: {a: outcomes(s, a) for a in (0, 1)} if s < STATES else {}
            for s in range(STATES + 1)}
```

运行阶段 1，先预测输出，再检查 `result.json`。随机样本可以失败，这也是环境的正常结果。

```bash
python MDP/code/practice.py --stage 1
```

## 第 2 步：实现一次可核对的计算

一次动作价值必须先对随机结果加权，不能对成功/失败结果取 max。末站继续配送的 Q=0.85×6+0.15×(−1)=4.95。

以下函数与完整脚本一致，不含省略号。若函数包含训练循环，先以阶段 2 只执行一轮更新；DQN 阶段 2 是 32 步预热后的一次梯度更新。

```python
def action_value(model, state, action, values):
    return sum(p * (r + (0 if done else GAMMA * values[ns]))
               for p, ns, r, done in model[state][action])
```

```bash
python MDP/code/practice.py --stage 2
```

检查首个 target/error/direction 或规划结果。目标、旧预测、更新后参数要分开记录，不要直接跳到最终回报。

## 第 3 步：加入循环与诊断

任务只向后推进，所以反向归纳能精确评价。用固定 π=[0.5,0.5] 对两个动作求平均，不取 max。

补上完整计算/训练函数：

```python
def policy_evaluation(model, policy):
    values = [0.0] * len(model)
    for s in reversed(range(STATES)):
        values[s] = sum(policy[s][a] * action_value(model, s, a, values) for a in (0, 1))
    return values
```

补齐连接主入口所需的函数（与完整脚本一致）：

```python
def run(args):
    model, policy = build_model(), [[0.5, 0.5] for _ in range(STATES)]
    result = {"stage": args.stage, "model": model}
    if args.stage >= 2:
        result["last_station_q"] = [action_value(model, 2, a, [0.0]*4) for a in (0, 1)]
    if args.stage >= 3:
        result["uniform_values"] = policy_evaluation(model, policy)
    if args.stage >= 4:
        result["evaluation"] = evaluate(policy, seed=args.seed + 10000)
    return result, []
```

阶段 3 执行完整预算但不做最终独立采样评价；MC/TD/Q 等解析日志仅用于核对，不参与训练目标。补上主入口后运行：

```python
if __name__ == "__main__":
    args = arguments("MDP", 1)
    save(args, *run(args))
```

```bash
python MDP/code/practice.py --stage 3 --seed 0
```

对照 `learning.csv` 检查变化：MC/TD 看固定策略误差，控制方法看策略回报，TRPO/PPO 还看策略变化诊断。若失败，先缩小到阶段 2 的一条样本或一批数据。

## 第 4 步：独立评价并保存成果

```bash
python MDP/code/practice.py --stage 4 --seed 0
python MDP/code/practice.py --stage 4 --seed 1
python MDP/code/practice.py --stage 4 --seed 2
```

默认输出 `runs/practice/MDP/seed0_stage4/`：`config.json` 保存阶段、种子和迭代预算，`result.json` 保存参数与评价；有迭代日志时写 `learning.csv`，DQN 另存 `model.pt`。学习率等固定常量见代码；自行修改时把差异写入实验笔记。重复同名配置会覆盖，要比较改动请指定 `--output runs/my_comparison/MDP`。

评价用独立随机数，`sampled_return` 是有限样本均值，`standard_error` 是均值标准误差，`exact_return` 是同一策略的模型期望。不能把一次失败路径当作策略平均表现，也不要把随机策略评价和贪心诊断混用。结果范围见[实际验证记录](../Programming/practice_validation.md)。

## 独立完成一个扩展

把每站的策略改成 [0.2,0.8]，重算 V，再采样核对。

先记录预期、修改点、预算和三个种子结果，再展开参考。

<details>
<summary>参考方向</summary>

将 run 中 policy 改为 [[0.2,0.8] for _ in range(STATES)]；模型奖励与概率不变。

</details>

完成后应能从空文件写出数据入口和更新循环，说明每个结果字段，并定位至少一个真实错误。DP 将不再固定策略，而是找最优动作。

[返回本章](README.md) · [基础 Python 教程](code/tutorial.md) · [实战总路线](../Programming/practices.md)
