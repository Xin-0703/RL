# 实战：规划最优配送路线

已知配送模型，比较接受保底与继续配送。用同步价值迭代让末站奖励逐轮向起点传播，并检查返回值的贝尔曼残差。

保留本章“为何引入 → 过程推导 → 总结 → 详细例题”的理论顺序，再用这里的任务完成实现。先按步骤写个人副本，再对照[完整实战代码](code/practice.py)。

## 第 0 步：任务、依赖与验收目标

本实战只需 Python 3.10+ 标准库。所有命令从仓库根目录运行。保留完整仓库：脚本复用 `Programming/delivery.py`、`Programming/practice_support.py` 与本章已有算法核心。环境与完整业务规则见[实战总路线](../Programming/practices.md)。

配送主任务状态 0/1/2 是三站，3 是终点；动作 0 保底利润 +1 并终止，动作 1 有 0.85 成功概率继续，失败 −1 终止；前两站成功奖励 −0.2，末站成功 +6 终止；γ=0.9。TRPO 实战改用单步订单情境任务，见实战总路线。

**验收目标：** 最优 V=[2.33206375,3.46675,4.95,0]，三个状态均选择继续配送，3 次同步扫描后 residual=0。

本章默认 `--iterations 20`，单位是同步扫描上限，通常 3 轮停止。各算法预算单位不同，默认结果不能直接作为公平性能排名。

## 第 1 步：先让数据流动

每个动作先算结果期望，外层才在可选动作之间取 max。

先建立 `my_practice.py`，按以下导入连接环境和算法；若放在别处，按实际位置调整 ROOT。建议直接在本章 `code/` 下创建个人副本。

```python
"""配送实战：同步价值迭代与贪心路线。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save

```

再写数据/采样函数：

```python
def backup(state, values):
    return [sum(p * (r + (0 if done else GAMMA * values[ns]))
                for p, ns, r, done in outcomes(state, a)) for a in (0, 1)]
```

运行阶段 1，先预测输出，再检查 `result.json`。随机样本可以失败，这也是环境的正常结果。

```bash
python DynamicProgramming/code/practice.py --stage 1
```

## 第 2 步：实现一次可核对的计算

新列表读取同一份 old，禁止在本轮覆盖旧值。观察第 1、2、3 轮的 v0，解释奖励传播。

以下函数与完整脚本一致，不含省略号。若函数包含训练循环，先以阶段 2 只执行一轮更新；DQN 阶段 2 是 32 步预热后的一次梯度更新。

```python
def sweep(old):
    # 整轮只读取 old，新值单独保存。
    return [max(backup(s, old)) for s in range(STATES)] + [0.0]
```

```bash
python DynamicProgramming/code/practice.py --stage 2
```

检查首个 target/error/direction 或规划结果。目标、旧预测、更新后参数要分开记录，不要直接跳到最终回报。

## 第 3 步：加入循环与诊断

每次扫描后另做一次备份计算返回值残差；residual=0 才表示这里的方程已精确满足。

补上完整计算/训练函数：

```python
def run(args):
    values, curve = [0.0] * (STATES + 1), []
    result = {"stage": args.stage, "initial_values": values[:]}
    if args.stage == 1:
        return result, curve
    for iteration in range(1, (1 if args.stage == 2 else args.iterations) + 1):
        values = sweep(values)
        residual = max(abs(x-y) for x, y in zip(values, sweep(values)))
        curve.append({"iteration": iteration, "v0": values[0], "residual": residual})
        if residual < 1e-12:
            break
    result.update(values=values, residual=residual, sweeps=len(curve))
    if args.stage >= 4:
        actions = [max(range(2), key=lambda a: backup(s, values)[a]) for s in range(STATES)]
        policy = [[float(a == best) for a in (0, 1)] for best in actions]
        result.update(actions=actions, evaluation=evaluate(policy, seed=args.seed + 10000))
    return result, curve
```

阶段 3 执行完整预算但不做最终独立采样评价；MC/TD/Q 等解析日志仅用于核对，不参与训练目标。补上主入口后运行：

```python
if __name__ == "__main__":
    args = arguments("DynamicProgramming", 20)
    save(args, *run(args))
```

```bash
python DynamicProgramming/code/practice.py --stage 3 --seed 0
```

对照 `learning.csv` 检查变化：MC/TD 看固定策略误差，控制方法看策略回报，TRPO/PPO 还看策略变化诊断。若失败，先缩小到阶段 2 的一条样本或一批数据。

## 第 4 步：独立评价并保存成果

```bash
python DynamicProgramming/code/practice.py --stage 4 --seed 0
python DynamicProgramming/code/practice.py --stage 4 --seed 1
python DynamicProgramming/code/practice.py --stage 4 --seed 2
```

默认输出 `runs/practice/DynamicProgramming/seed0_stage4/`：`config.json` 保存阶段、种子和迭代预算，`result.json` 保存参数与评价；有迭代日志时写 `learning.csv`，DQN 另存 `model.pt`。学习率等固定常量见代码；自行修改时把差异写入实验笔记。重复同名配置会覆盖，要比较改动请指定 `--output runs/my_comparison/DynamicProgramming`。

评价用独立随机数，`sampled_return` 是有限样本均值，`standard_error` 是均值标准误差，`exact_return` 是同一策略的模型期望。不能把一次失败路径当作策略平均表现，也不要把随机策略评价和贪心诊断混用。结果范围见[实际验证记录](../Programming/practice_validation.md)。

## 独立完成一个扩展

把同步扫描改为从末站到起点的原地扫描，比较扫描次数。

先记录预期、修改点、预算和三个种子结果，再展开参考。

<details>
<summary>参考方向</summary>

按 reversed(range(STATES)) 更新 values[s]=max(backup(s,values))；此无环任务一轮可传播到起点，必须说明已改变更新顺序。

</details>

完成后应能从空文件写出数据入口和更新循环，说明每个结果字段，并定位至少一个真实错误。MC 隐去模型概率，仅从完整交互回合估值。

[返回本章](README.md) · [基础 Python 教程](code/tutorial.md) · [实战总路线](../Programming/practices.md)
