"""从零：同一份旧 TD 误差驱动两个独立参数更新。"""
import math


if __name__ == "__main__":
    logits, values = [0.0, 0.0], [2.0, 5.0]
    probability = [0.5, 0.5]
    action, reward, gamma = 1, -1.0, 0.9
    target = reward + gamma * values[1]
    delta = target - values[0]
    actor_direction = [delta * (float(a == action) - p) for a, p in enumerate(probability)]
    new_logits = [z + 0.1 * g for z, g in zip(logits, actor_direction)]
    new_values = values[:]
    new_values[0] += 0.2 * delta
    p1 = 1 / (1 + math.exp(new_logits[0] - new_logits[1]))
    print({"target": target, "delta": delta, "logits": new_logits,
           "V": new_values, "p1": p1})
    assert all(abs(actual - expected) < 1e-12
               for actual, expected in zip(new_logits, [-0.075, 0.075]))
    assert abs(new_values[0] - 2.3) < 1e-12
    assert values == [2.0, 5.0]
    assert abs(p1 - 0.5374298453437496) < 1e-12
