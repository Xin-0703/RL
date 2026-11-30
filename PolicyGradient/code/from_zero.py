"""从零：二动作 softmax 的一次 REINFORCE 更新。"""
import math


def softmax(logits):
    maximum = max(logits)
    weights = [math.exp(z - maximum) for z in logits]
    return [w / sum(weights) for w in weights]


def direction(logits, action, advantage, time_weight=1.0):
    probabilities = softmax(logits)
    return [time_weight * advantage * (float(a == action) - p)
            for a, p in enumerate(probabilities)]


if __name__ == "__main__":
    old = [0.0, 0.0]
    gradient = direction(old, action=1, advantage=2.0)
    new = [z + 0.1 * g for z, g in zip(old, gradient)]
    print({"gradient": gradient, "logits": new, "probabilities": softmax(new)})
    assert gradient == [-1.0, 1.0]
    assert abs(softmax(new)[1] - 0.549833997312478) < 1e-12
    assert old == [0.0, 0.0]
