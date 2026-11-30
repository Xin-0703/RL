"""从零：单参数、精确期望 bandit 的局部 TRPO 步与回溯。"""
import math


def sigmoid(theta):
    return 1 / (1 + math.exp(-theta))


if __name__ == "__main__":
    old_theta, delta = 0.0, 0.01
    p0 = sigmoid(old_theta)
    # 奖励 [0,2]，单 logit 梯度与 Fisher。
    g, fisher = 2 * p0 * (1 - p0), p0 * (1 - p0)
    direction = g / fisher
    full_step = math.sqrt(2 * delta / (g * direction)) * direction
    accepted = old_theta
    for j in range(10):
        fraction = 0.5**j
        candidate = old_theta + fraction * full_step
        p = sigmoid(candidate)
        kl = (1 - p0) * math.log((1 - p0) / (1 - p)) + p0 * math.log(p0 / p)
        gain = 2 * (p - p0)
        if kl <= delta and gain > 0 and gain >= 0.1 * fraction * g * full_step:
            accepted = candidate
            break
    print({"theta": accepted, "p1": sigmoid(accepted), "kl": kl})
    assert abs(accepted - math.sqrt(0.08)) < 1e-12
    assert kl <= delta
