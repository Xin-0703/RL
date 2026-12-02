# 实战：为三类订单选择配送方式

切换为单步订单情境任务：普通/加急/夜间订单按 0.5/0.3/0.2 出现，动作 0/1 的利润分别为 (1,3)、(2,−1)、(0,4)。用精确期望集中检查自然梯度、KL 预算与回溯。

保留本章“为何引入 → 过程推导 → 总结 → 详细例题”的理论顺序，再用这里的任务完成实现。先按步骤写个人副本，再对照[完整实战代码](code/practice.py)。

## 第 0 步：任务、依赖与验收目标

本实战只需 Python 3.10+ 标准库。所有命令从仓库根目录运行。保留完整仓库：脚本复用 `Programming/delivery.py`、`Programming/practice_support.py` 与本章已有算法核心。环境与完整业务规则见[实战总路线](../Programming/practices.md)。

配送主任务状态 0/1/2 是三站，3 是终点；动作 0 保底利润 +1 并终止，动作 1 有 0.85 成功概率继续，失败 −1 终止；前两站成功奖励 −0.2，末站成功 +6 终止；γ=0.9。TRPO 使用本页另列的单步情境任务。

**验收目标：** 最优动作分别为 [1,0,1]，最优加权期望利润 2.9；默认从 1.55 逐步接近 2.9。评价阶段才采样订单，有限样本均值不必等于 2.9。

本章默认 `--iterations 25`，单位是精确期望优化轮数，不消耗训练样本。各算法预算单位不同，默认结果不能直接作为公平性能排名。

## 第 1 步：先让数据流动

三个上下文各有一个独立 logit。这个实战的模型已知，没有多步路径、采样优势或 Critic。

先建立 `my_practice.py`，按以下导入连接环境和算法；若放在别处，按实际位置调整 ROOT。建议直接在本章 `code/` 下创建个人副本。

```python
"""配送方式选择实战：精确期望上下文 bandit 的多轮 TRPO。"""
import random
from trpo_demo import Problem, sigmoid, objective, trpo_step
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save

```

再写数据/采样函数：

```python
def make_problem():
    # 普通/加急/夜间订单；动作 0 普通配送，动作 1 专线配送。
    return Problem((0.5, 0.3, 0.2), ((1.0, 3.0), (2.0, -1.0), (0.0, 4.0)))
```

运行阶段 1，先预测输出，再检查 `result.json`。随机样本可以失败，这也是环境的正常结果。

```bash
python TRPO/code/practice.py --stage 1
```

## 第 2 步：实现一次可核对的计算

trpo_step 内求梯度与 Fisher 向量积，通过 CG 解方向，再按 delta=0.01 缩放并检查完整 KL。

以下函数与完整脚本一致，不含省略号。若函数包含训练循环，先以阶段 2 只执行一轮更新；DQN 阶段 2 是 32 步预热后的一次梯度更新。

```python
def run(args):
    problem, theta, curve = make_problem(), [0.0]*3, []
    result = {"stage": args.stage, "weights": problem.weights, "rewards": problem.rewards}
    if args.stage == 1:
        result["initial_return"] = objective(problem, theta)
        return result, curve
    for i in range(1, (1 if args.stage == 2 else args.iterations)+1):
        old = theta[:]
        theta, info = trpo_step(problem, old, delta=0.01, damping=0.001)
        if i == 1:
            result["first_line_search"] = info
        curve.append({"iteration": i, "exact_return": objective(problem, theta),
                      "kl": info["kl"], "fraction": info["fraction"], "accepted": info["accepted"]})
    result.update(theta=theta, policy=[[1-sigmoid(t), sigmoid(t)] for t in theta])
    if args.stage >= 4:
        result.update(optimal_return=sum(w*max(r) for w, r in zip(problem.weights, problem.rewards)),
                      evaluation=evaluate_contexts(problem, theta, args.seed+10000))
    return result, curve
```

```bash
python TRPO/code/practice.py --stage 2
```

检查首个 target/error/direction 或规划结果。目标、旧预测、更新后参数要分开记录，不要直接跳到最终回报。

## 第 3 步：加入循环与诊断

每轮从同一个 old 生成所有回溯候选；只有通过预算与增益条件才接受，失败保留旧参数。记录每轮 kl/fraction/accepted。

补齐连接主入口所需的函数（与完整脚本一致）：

```python
def evaluate_contexts(problem, theta, seed):
    rng, totals = random.Random(seed), []
    for _ in range(5000):
        context = rng.choices(range(3), weights=problem.weights)[0]
        action = int(rng.random() < sigmoid(theta[context]))
        totals.append(problem.rewards[context][action])
    mean = sum(totals)/len(totals)
    variance = sum((x-mean)**2 for x in totals)/(len(totals)-1)
    return {"sampled_return": mean, "standard_error": (variance/len(totals))**0.5,
            "exact_return": objective(problem, theta)}
```

阶段 3 执行完整预算但不做最终独立采样评价；MC/TD/Q 等解析日志仅用于核对，不参与训练目标。补上主入口后运行：

```python
if __name__ == "__main__":
    args = arguments("TRPO", 25)
    save(args, *run(args))
```

```bash
python TRPO/code/practice.py --stage 3 --seed 0
```

对照 `learning.csv` 检查变化：MC/TD 看固定策略误差，控制方法看策略回报，TRPO/PPO 还看策略变化诊断。若失败，先缩小到阶段 2 的一条样本或一批数据。

## 第 4 步：独立评价并保存成果

```bash
python TRPO/code/practice.py --stage 4 --seed 0
python TRPO/code/practice.py --stage 4 --seed 1
python TRPO/code/practice.py --stage 4 --seed 2
```

默认输出 `runs/practice/TRPO/seed0_stage4/`：`config.json` 保存阶段、种子和迭代预算，`result.json` 保存参数与评价；有迭代日志时写 `learning.csv`，DQN 另存 `model.pt`。学习率等固定常量见代码；自行修改时把差异写入实验笔记。重复同名配置会覆盖，要比较改动请指定 `--output runs/my_comparison/TRPO`。

评价用独立随机数，`sampled_return` 是有限样本均值，`standard_error` 是均值标准误差，`exact_return` 是同一策略的模型期望。不能把一次失败路径当作策略平均表现，也不要把随机策略评价和贪心诊断混用。结果范围见[实际验证记录](../Programming/practice_validation.md)。

## 独立完成一个扩展

把 delta 从 0.01 改成 0.1，对比 first_line_search 的候选与接受比例。

先记录预期、修改点、预算和三个种子结果，再展开参考。

<details>
<summary>参考方向</summary>

修改 trpo_step 的 delta；预算增大不保证完整步都满足非线性 KL，检查 attempts 而非只看最终 theta。

</details>

完成后应能从空文件写出数据入口和更新循环，说明每个结果字段，并定位至少一个真实错误。PPO 返回多步配送环境，用采样优势与裁剪一阶多轮更新。

[返回本章](README.md) · [基础 Python 教程](code/tutorial.md) · [实战总路线](../Programming/practices.md)
