"""从零：检查正负优势裁剪，并计算冻结二元样本的一个梯度步。"""
import math


def clipped(ratio, advantage, epsilon):
    bounded = min(1 + epsilon, max(1 - epsilon, ratio))
    value = min(ratio * advantage, bounded * advantage)
    inactive = ((advantage > 0 and ratio >= 1 + epsilon)
                or (advantage < 0 and ratio <= 1 - epsilon))
    return value, 0.0 if inactive else ratio * advantage


if __name__ == "__main__":
    theta, old_p = 0.0, 0.5
    samples = [(0, -1.0), (1, 1.0)]
    gradient = 0.0
    p = 1 / (1 + math.exp(-theta))
    for action, advantage in samples:
        probability = p if action else 1 - p
        value, coefficient = clipped(probability / old_p, advantage, 0.2)
        gradient += coefficient * (action - p) / len(samples)
    theta += 0.4 * gradient
    print({"gradient": gradient, "theta": theta, "p1": 1 / (1 + math.exp(-theta))})
    assert abs(theta - 0.2) < 1e-12
    assert clipped(1.3, 2, 0.2) == (2.4, 0.0)
    assert clipped(0.7, 2, 0.2)[1] > 0  # 有害方向仍有纠正梯度。
