"""从零：计算一次 TD(0)，再按时间顺序处理两步自然终止轨迹。"""
def update(values, state, reward, next_state, terminated, gamma, alpha):
    target = reward if terminated else reward + gamma * values[next_state]
    error = target - values[state]
    values[state] += alpha * error
    return target, error


if __name__ == "__main__":
    values = [2.0, 5.0, 0.0]
    # 不等开箱结果，第一步就计算并更新。
    target, error = update(values, 0, -1.0, 1, False, 0.9, 0.1)
    print("enter cave", {"target": target, "error": error, "V": values[:]})
    assert abs(values[0] - 2.15) < 1e-12
    update(values, 1, 8.0, 2, True, 0.9, 0.1)
    print("open chest", values)
    assert abs(values[1] - 5.3) < 1e-12
    assert abs(values[0] - 2.15) < 1e-12  # 不自动回头重算第一步。
