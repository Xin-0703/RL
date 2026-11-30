"""从零：先更新宝箱 Q，再观察它如何影响下一次山洞目标。"""
def update(q, s, a, reward, next_state, terminated, gamma, alpha):
    target = reward if terminated else reward + gamma * max(q[next_state])
    error = target - q[s][a]
    q[s][a] += alpha * error
    return target, error


if __name__ == "__main__":
    q = [[2.0, 1.0], [4.0, -1.0]]  # 必须使用独立行，避免 [[0,0]]*2 别名。
    update(q, 0, 1, -1, 1, False, 0.9, 0.5)
    assert abs(q[0][1] - 1.8) < 1e-12
    update(q, 1, 0, 8, 2, True, 0.9, 0.5)  # 终止分支不访问不存在的 q[2]。
    assert q[1][0] == 6
    target, error = update(q, 0, 1, -1, 1, False, 0.9, 0.5)
    print({"target": target, "error": error, "Q": q})
    assert abs(target - 4.4) < 1e-12
    assert abs(q[0][1] - 3.1) < 1e-12
