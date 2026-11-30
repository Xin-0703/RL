# PPO 详细例题索引

完整解答在[主讲义第四部分](README.md#worked-examples)，接在“为何引入 → 过程推导 → 总结”之后。

| 例题 | 计算内容 |
| --- | --- |
| [1：四个裁剪分支](README.md#example-1) | 正负优势、原项与裁剪项、平台与纠正方向 |
| [2：小批目标与梯度](README.md#example-2) | 旧概率、比率、逐项 min、平均与负损失 |
| [3：一次 Actor 更新](README.md#example-3) | 得分函数、参数步、概率、旧分母与 KL |
| [4：裁剪不保证比率上界](README.md#example-4) | 大学习率越过平台的反例 |
| [5：GAE 与 Critic](README.md#example-5) | 固定优势、λ-return 目标与价值更新 |
| [6：KL 提前停止](README.md#example-6) | 越阈值后保留的参数、越界和平台比例 |

[从为何引入开始](README.md#motivation) · [实验](code/README.md) · [练习](exercises.md)
