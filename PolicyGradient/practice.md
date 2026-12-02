# 实战：直接优化机器人配送概率

给每站两个动作各一个 logit，直接优化从起点计算的折扣回报。固定整批旧策略采样，再用完整回报与历史基线更新。

保留本章“为何引入 → 过程推导 → 总结 → 详细例题”的理论顺序，再用这里的任务完成实现。先按步骤写个人副本，再对照[完整实战代码](code/practice.py)。

## 第 0 步：任务、依赖与验收目标

本实战只需 Python 3.10+ 标准库。所有命令从仓库根目录运行。保留完整仓库：脚本复用 `Programming/delivery.py`、`Programming/practice_support.py` 与本章已有算法核心。环境与完整业务规则见[实战总路线](../Programming/practices.md)。

配送主任务状态 0/1/2 是三站，3 是终点；动作 0 保底利润 +1 并终止，动作 1 有 0.85 成功概率继续，失败 −1 终止；前两站成功奖励 −0.2，末站成功 +6 终止；γ=0.9。TRPO 实战改用单步订单情境任务，见实战总路线。

**验收目标：** 随机策略期望 J 应高于初始均匀策略 0.905311；默认预算接近最优但保留小概率保底动作，报告随机策略而非只报告贪心。

本章默认 `--iterations 400`，单位是批次数；每批 64 个完整回合。各算法预算单位不同，默认结果不能直接作为公平性能排名。

## 第 1 步：先让数据流动

保存采样时动作概率，构造原算法的 Step/Episode；所有轨迹完整自然终止，不使用截断补零。

先建立 `my_practice.py`，按以下导入连接环境和算法；若放在别处，按实际位置调整 ROOT。建议直接在本章 `code/` 下创建个人副本。

```python
"""配送实战：冻结策略采样，REINFORCE 与历史基线。"""
import random
from reinforce import Step, Episode, softmax, batch_gradient, update_logits, HistoricalBaseline, returns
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
    state, steps = env.reset(), []
    for _ in range(STATES):
        probabilities = softmax(logits[state])
        action = sample_action(probabilities, rng)
        ns, reward, done = env.step(action)
        steps.append(Step(state, action, reward, tuple(probabilities)))
        if done:
            return Episode(tuple(steps))
        state = ns
    raise RuntimeError("incomplete policy-gradient episode")
```

运行阶段 1，先预测输出，再检查 `result.json`。随机样本可以失败，这也是环境的正常结果。

```bash
python PolicyGradient/code/practice.py --stage 1
```

## 第 2 步：实现一次可核对的计算

先看 batch_gradient：按回合数平均 gamma**t*(G-baseline)*(one_hot-p)。基线快照来自之前批次。

以下函数与完整脚本一致，不含省略号。若函数包含训练循环，先以阶段 2 只执行一轮更新；DQN 阶段 2 是 32 步预热后的一次梯度更新。

```python
def run(args):
    env, rng = Delivery(args.seed), random.Random(args.seed+1)
    logits, baseline, curve = [[0.0, 0.0] for _ in range(STATES)], HistoricalBaseline(STATES), []
    result = {"stage": args.stage}
    if args.stage == 1:
        episode = collect(env, logits, rng)
        result["episode"] = [vars(step) for step in episode.steps]
        result["returns"] = returns(episode, GAMMA)
        return result, curve
    for i in range(1, (1 if args.stage == 2 else args.iterations)+1):
        batch = [collect(env, logits, rng) for _ in range(64)]
        direction = batch_gradient(batch, GAMMA, baseline.values[:])
        logits = update_logits(logits, direction, 0.1)
        # 当前样本先用于 Actor，然后才拟合基线，供下一批使用。
        baseline.fit_after_batch(batch, GAMMA)
        if i == 1:
            result["first_direction"] = direction
        if i == 1 or i % 10 == 0:
            curve.append({"batch": i, "episodes": i*64,
                          "exact_return": exact_values([softmax(row) for row in logits])[0][0]})
    policy = [softmax(row) for row in logits]
    result.update(logits=logits, policy=policy, baseline=baseline.values)
    if args.stage >= 4:
        result["evaluation"] = evaluate(policy, seed=args.seed+10000)
    return result, curve
```

```bash
python PolicyGradient/code/practice.py --stage 2
```

检查首个 target/error/direction 或规划结果。目标、旧预测、更新后参数要分开记录，不要直接跳到最终回报。

## 第 3 步：加入循环与诊断

Actor 更新完成后才拟合历史基线；每批重新与环境交互，不能把上一批概率当成本批新策略。

阶段 3 执行完整预算但不做最终独立采样评价；MC/TD/Q 等解析日志仅用于核对，不参与训练目标。补上主入口后运行：

```python
if __name__ == "__main__":
    args = arguments("PolicyGradient", 400)
    save(args, *run(args))
```

```bash
python PolicyGradient/code/practice.py --stage 3 --seed 0
```

对照 `learning.csv` 检查变化：MC/TD 看固定策略误差，控制方法看策略回报，TRPO/PPO 还看策略变化诊断。若失败，先缩小到阶段 2 的一条样本或一批数据。

## 第 4 步：独立评价并保存成果

```bash
python PolicyGradient/code/practice.py --stage 4 --seed 0
python PolicyGradient/code/practice.py --stage 4 --seed 1
python PolicyGradient/code/practice.py --stage 4 --seed 2
```

默认输出 `runs/practice/PolicyGradient/seed0_stage4/`：`config.json` 保存阶段、种子和迭代预算，`result.json` 保存参数与评价；有迭代日志时写 `learning.csv`，DQN 另存 `model.pt`。学习率等固定常量见代码；自行修改时把差异写入实验笔记。重复同名配置会覆盖，要比较改动请指定 `--output runs/my_comparison/PolicyGradient`。

评价用独立随机数，`sampled_return` 是有限样本均值，`standard_error` 是均值标准误差，`exact_return` 是同一策略的模型期望。不能把一次失败路径当作策略平均表现，也不要把随机策略评价和贪心诊断混用。结果范围见[实际验证记录](../Programming/practice_validation.md)。

## 独立完成一个扩展

暂时将基线固定为零，对比多种子方向范数与最终 J。

先记录预期、修改点、预算和三个种子结果，再展开参考。

<details>
<summary>参考方向</summary>

把 batch_gradient 的第三个参数改成 [0.0]*STATES；不要先用当前批拟合基线再给同批自身加权。

</details>

完成后应能从空文件写出数据入口和更新循环，说明每个结果字段，并定位至少一个真实错误。Actor-Critic 用当前价值估计替换完整尾部回报。

[返回本章](README.md) · [基础 Python 教程](code/tutorial.md) · [实战总路线](../Programming/practices.md)
