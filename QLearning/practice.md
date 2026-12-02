# 实战：学习探索与贪心配送策略

机器人不再固定均匀策略。训练保留 ε=0.3 探索，目标使用下一状态 max Q；独立评价训练行为与最终贪心路线。

保留本章“为何引入 → 过程推导 → 总结 → 详细例题”的理论顺序，再用这里的任务完成实现。先按步骤写个人副本，再对照[完整实战代码](code/practice.py)。

## 第 0 步：任务、依赖与验收目标

本实战只需 Python 3.10+ 标准库。所有命令从仓库根目录运行。保留完整仓库：脚本复用 `Programming/delivery.py`、`Programming/practice_support.py` 与本章已有算法核心。环境与完整业务规则见[实战总路线](../Programming/practices.md)。

配送主任务状态 0/1/2 是三站，3 是终点；动作 0 保底利润 +1 并终止，动作 1 有 0.85 成功概率继续，失败 −1 终止；前两站成功奖励 −0.2，末站成功 +6 终止；γ=0.9。TRPO 实战改用单步订单情境任务，见实战总路线。

**验收目标：** 最优 Q 三行为 [1,2.33206375]、[1,3.46675]、[1,4.95]；贪心全选继续，固定探索行为价值更低。随机转移下 Q 会有误差。

本章默认 `--iterations 30000`，单位是完整回合数。各算法预算单位不同，默认结果不能直接作为公平性能排名。

## 第 1 步：先让数据流动

先看阶段 1 的单条转移。初始化三行独立 Q 和访问计数，终点没有 Q 行。

先建立 `my_practice.py`，按以下导入连接环境和算法；若放在别处，按实际位置调整 ROOT。建议直接在本章 `code/` 下创建个人副本。

```python
"""配送实战：epsilon-greedy 采样，Q-learning 学最优配送路线。"""
import random
from q_learning import choose_action, epsilon_probabilities, update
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
python QLearning/code/practice.py --stage 1
```

## 第 2 步：实现一次可核对的计算

对每个 (s,a) 用 N^(-0.6) 步长；终止分支在 update 中直接令 target=reward，不访问不存在的终点行。

以下函数与完整脚本一致，不含省略号。若函数包含训练循环，先以阶段 2 只执行一轮更新；DQN 阶段 2 是 32 步预热后的一次梯度更新。

```python
def run(args):
    env, rng = Delivery(args.seed), random.Random(args.seed+1)
    q, counts, curve = [[0.0, 0.0] for _ in range(STATES)], [[0, 0] for _ in range(STATES)], []
    result = {"stage": args.stage}
    if args.stage == 1:
        result["transition"] = [0, 1, *env.step(1)]
        return result, curve
    for i in range(1, (1 if args.stage == 2 else args.iterations) + 1):
        state = env.reset()
        for t in range(STATES):
            action = choose_action(q[state], 0.3, rng)
            ns, reward, done = env.step(action)
            counts[state][action] += 1
            alpha = counts[state][action] ** -0.6
            target, error = update(q, state, action, reward, ns, done, GAMMA, alpha)
            if i == 1 and t == 0:
                result["first_update"] = {"target": target, "error": error, "alpha": alpha}
            if done:
                break
            state = ns
        if i == 1 or i % 100 == 0:
            policy = [epsilon_probabilities(row, 0) for row in q]
            curve.append({"episode": i, "greedy_return": exact_values(policy)[0][0]})
    result.update(q=q, counts=counts)
    if args.stage >= 4:
        greedy = [epsilon_probabilities(row, 0) for row in q]
        behavior = [epsilon_probabilities(row, 0.3) for row in q]
        result.update(reference_q=exact_values()[1], greedy_policy=greedy,
                      evaluation=evaluate(greedy, seed=args.seed+10000),
                      behavior_evaluation=evaluate(behavior, seed=args.seed+20000))
    return result, curve
```

```bash
python QLearning/code/practice.py --stage 2
```

检查首个 target/error/direction 或规划结果。目标、旧预测、更新后参数要分开记录，不要直接跳到最终回报。

## 第 3 步：加入循环与诊断

每步按当前 ε-greedy 采样动作，写回当前元素。模型最优值只在阶段 4 出现，不用来生成训练目标。

阶段 3 执行完整预算但不做最终独立采样评价；MC/TD/Q 等解析日志仅用于核对，不参与训练目标。补上主入口后运行：

```python
if __name__ == "__main__":
    args = arguments("QLearning", 30000)
    save(args, *run(args))
```

```bash
python QLearning/code/practice.py --stage 3 --seed 0
```

对照 `learning.csv` 检查变化：MC/TD 看固定策略误差，控制方法看策略回报，TRPO/PPO 还看策略变化诊断。若失败，先缩小到阶段 2 的一条样本或一批数据。

## 第 4 步：独立评价并保存成果

```bash
python QLearning/code/practice.py --stage 4 --seed 0
python QLearning/code/practice.py --stage 4 --seed 1
python QLearning/code/practice.py --stage 4 --seed 2
```

默认输出 `runs/practice/QLearning/seed0_stage4/`：`config.json` 保存阶段、种子和迭代预算，`result.json` 保存参数与评价；有迭代日志时写 `learning.csv`，DQN 另存 `model.pt`。学习率等固定常量见代码；自行修改时把差异写入实验笔记。重复同名配置会覆盖，要比较改动请指定 `--output runs/my_comparison/QLearning`。

评价用独立随机数，`sampled_return` 是有限样本均值，`standard_error` 是均值标准误差，`exact_return` 是同一策略的模型期望。不能把一次失败路径当作策略平均表现，也不要把随机策略评价和贪心诊断混用。结果范围见[实际验证记录](../Programming/practice_validation.md)。

## 独立完成一个扩展

ε 改为 0，再检查第三站各动作访问次数。

先记录预期、修改点、预算和三个种子结果，再展开参考。

<details>
<summary>参考方向</summary>

在初始零表、均分并列的约定下，过早选择保底可能减少深层覆盖；报告 counts 和多个种子，不能保证 ε=0 总失败或总成功。

</details>

完成后应能从空文件写出数据入口和更新循环，说明每个结果字段，并定位至少一个真实错误。DQN 使用网络共享参数表达 Q，同时加入回放与延迟目标。

[返回本章](README.md) · [基础 Python 教程](code/tutorial.md) · [实战总路线](../Programming/practices.md)
