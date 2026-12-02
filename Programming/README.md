# 强化学习 Python：从看懂公式到独立实现

目标不是背下训练脚本，而是能把一个公式拆成数据、单步计算、循环与验证，并解释每个中间量。各章现在同时提供：`from_zero.py` 最小可运行核心、`tutorial.md` 分步教程、原有完整实验代码。

## 一、先掌握共同基础

前五章只需要 Python 标准库：变量、列表、字典、元组、索引、条件、循环、函数返回值、局部随机数、读写 JSON/CSV。DQN 再加入 NumPy/PyTorch、张量形状、自动微分与优化器。无需在第一章就学会所有框架。

```python
# 两行必须是独立对象：修改一个状态的 Q 不应改另一个状态。
q = [[0.0, 0.0] for _ in range(2)]
q[0][1] = 2.0
assert q[1][1] == 0.0

# 更新前先保存误差，而不是先写回参数再算目标。
prediction, target, alpha = 1.0, 2.6, 0.5
error = target - prediction
new_prediction = prediction + alpha * error
assert abs(new_prediction - 1.8) < 1e-12
```

阅读代码时，先给每个变量写四个标签：**表示什么、什么类型/形状、由谁产生、什么时候变化**。例如 PPO 的优势是冻结数值，当前 log probability 是随参数变化的输出；把这两者混在一起会直接改变算法。

## 二、逐章动手路线

| 顺序 | 教程 | 最小脚本学会什么 | 下一层完整实现 |
| --- | --- | --- | --- |
| 1 | [MDP](../MDP/code/tutorial.md) | 字典建模、结果期望 | 模型校验、价值方程与规划入口 |
| 2 | [DP](../DynamicProgramming/code/tutorial.md) | 同步一轮备份 | PI/VI、残差、停止与计算计数 |
| 3 | [MC](../MonteCarlo/code/tutorial.md) | 反向回报、正向首次访问 | 采样器、均值表、探索与控制 |
| 4 | [TD](../TD/code/tutorial.md) | 单步目标、误差、在线更新 | 固定策略预测与 MC 对照 |
| 5 | [Q-learning](../QLearning/code/tutorial.md) | 二维 Q 表与 max 目标 | ε-greedy、SARSA、训练与评价 |
| 6 | [DQN](../DQN/code/tutorial.md) | 张量 gather、固定目标、反传 | 在线交互、回放、目标同步与保存 |
| 7 | [策略梯度](../PolicyGradient/code/tutorial.md) | softmax 与显式得分梯度 | 轨迹梯度、基线、独立评价 |
| 8 | [Actor-Critic](../ActorCritic/code/tutorial.md) | 旧 TD 误差驱动两套参数 | 冻结批次、两个损失与价值跟踪 |
| 9 | [TRPO](../TRPO/code/tutorial.md) | 自然梯度步与候选检查 | 向量积、CG、阻尼与失败恢复 |
| 10 | [PPO](../PPO/code/tutorial.md) | 分段裁剪与显式方向 | GAE、冻结数据、多轮小批与 KL |

最小脚本是算法核心的练习，不冒充完整训练：例如 DQN 脚本用四条固定转移检查优化过程，TRPO 脚本用精确一步期望。完整实验的适用范围见各章说明。

完成最小更新后进入[十章实战项目路线](practices.md)：每章都有真实环境交互或模型规划、分阶段代码、独立评价和扩展练习。

## 三、每个算法都按五步写

1. **只实现数据与一个例子。** 先打印一条状态/动作/奖励，手算目标，确认环境接口。
2. **只实现一次更新。** 把 target、prediction、error、direction 单独输出；使用讲义确定数值断言。
3. **增加循环。** 把单步函数放进轨迹/回合/批次循环；明确什么时候 reset、什么时候停止、哪些参数要冻结。
4. **增加诊断。** 与解析值或有限差分核对；随机评价使用独立 RNG。日志记录问题定义、配置与结果。
5. **独立改一个功能。** 按教程任务修改学习率、访问规则、目标或损失；先写预期再运行。成功后尝试关掉示例，从空文件重写核心。

每章一份练习副本即可。错误先缩小到一条样本，核对计算，再恢复随机采样；不必在不理解误差来源时同时调整多个超参数。

## 四、运行与验证

在仓库根目录运行单个最小脚本：

```bash
python TD/code/from_zero.py
python QLearning/code/from_zero.py
python DQN/code/from_zero.py
```

前两个无需安装依赖；DQN 按[依赖说明](../DQN/code/README.md)安装后运行。运行全部最小脚本：

```bash
python Programming/check_examples.py
```

如果本机暂未安装 PyTorch，可执行 `python Programming/check_examples.py --skip-dqn`，其余九章仍会验证。脚本通过子进程从仓库根目录运行，每份示例自带关键数值断言；它不替代完整训练测试或多种子实验。

实际运行范围与结果见[验证记录](validation.md)。

## 五、提交给自己的学习记录

```text
算法与文件：
输入类型/形状：
目标与预测如何计算：
哪些对象固定，哪些对象修改：
一次更新的手算结果与运行结果：
我加入的功能与预期：
失败过的断言、具体原因与修复：
不看参考能重写到哪一步：
```

完成标准是能解释并重写核心、定位一个真实错误、扩展一个功能；只运行成功还不足以说明已经掌握实现。

[返回理论学习路线](../README.md)
