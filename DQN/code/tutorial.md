# DQN：从 Q 表索引到张量与反向传播

完成基础更新后，进入[章节实战：分步代码、训练与独立评价](../practice.md)。

本教程把公式拆成可以亲手写的函数。建议先建个人练习副本；先预测输出、再运行、最后对照完整实现。最小脚本只演示核心计算，完整实验承担交互、日志和评价。

## 第 0 步：准备 Python 与目标

需要：NumPy、PyTorch 张量、shape、nn.Module、优化器；环境安装见实验说明。本章先完成一个可核对的数值更新，再增加循环和工程细节。

```bash
python DQN/code/from_zero.py
```

除 DQN 需要 PyTorch 外，各章最小脚本均只用标准库。DQN 安装步骤见[实验说明](README.md)。所有命令从仓库根目录执行。

## 第 1 步：先选对数据结构

最小脚本的 states/next_states 形状为 [B,2]，actions/rewards/terminated 为 [B]；网络输出 [B,2]。`gather(1,actions[:,None]).squeeze(1)` 取每条经验执行动作的 Q，结果必须为 [B]。

在纸上列出每个变量的类型、维度/键、是否可变、谁负责更新。先运行[最小完整脚本](from_zero.py)，再尝试不看代码重写。

## 第 2 步：只写一个可检查的计算

核心位置是 `main 中 target / prediction / loss`。先在 no_grad 中用目标网络构造 y，再从在线网络取预测并计算平方损失；zero_grad、backward、step 各有职责。目标网络定期复制参数，不能由优化器更新。

预期结果：训练后两状态 Q 近似 [[3,6.2],[8,−4]]；目标网络没有梯度。

调试时打印 target、prediction、error 或方向，逐项对照讲义例题；最后参数不对时，不要只调学习率掩盖中间错误。脚本末尾的断言提供数值验收。

## 第 3 步：从核心扩展到完整实现

按下表顺序阅读并实现[train.py](train.py)，每完成一层就运行一次。不要先复制整个训练文件再猜测哪里出错。

| 顺序与函数 | 这一层负责什么 |
| --- | --- |
| 1. `QNetwork / Transition` | 状态到动作价值输出；经验字段与 dtype |
| 2. `ReplayBuffer` | 复制观测、随机抽样、堆叠批次；不是直接复制最小脚本的四条固定数据 |
| 3. `compute_targets / optimize` | 停止目标梯度、gather 所选值、反传与更新 |
| 4. `train / evaluate` | 增加真实在线探索、回放预热、目标同步、独立评价与检查点 |

输入→中间计算→参数更新→评价，是四种不同职责。函数名不必与示例完全相同，但数据流与冻结时序必须一致。完整实验命令、参数和产物见[实验说明](README.md)。

## 第 4 步：独立编程任务

在副本里打印一批 states、actions、all_q、selected_q、targets 的 shape；随后将平方损失换成 smooth_l1_loss，再比较一个大 TD 误差样本的梯度。

先提交自己的计算过程或保存学习笔记，再展开核对。

<details>
<summary>检查方法与参考结果</summary>

selected_q 和 targets 都应为 [B]。平方损失梯度随误差线性增长；默认 beta=1 的 Huber 大误差梯度幅度被限制。比较时先核对 reduction 和是否有 1/2 因子。

</details>

## 第 5 步：学会定位错误

常见问题：[B,1] 与 [B] 相减广播成 [B,B]；目标没有 no_grad；调用 backward 前没清梯度；把 Q 输出 softmax 当概率。

出现失败时，先只保留一个状态/一条样本，核对中间量；再恢复批量与随机性。浮点数用容差比较，不能要求训练样本的每次回报都等于期望。

完成标准：能独立重写最小脚本，解释完整文件中四层职责，并完成上面的一个修改任务。把结果记到[编程路线](../../Programming/README.md)建议的学习记录中。

[返回理论讲义](../README.md) · [最小脚本](from_zero.py) · [完整实验](README.md)
