"""从零：已获得完整回合后，计算回报并按首次访问更新均值。"""
# (状态, 奖励)；这里假设该轨迹已自然终止。
episode = [("start", -1.0), ("cave", 8.0)]


def returns(rewards, gamma):
    result = [0.0] * len(rewards)
    tail = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        tail = rewards[t] + gamma * tail
        result[t] = tail
    return result


def first_visit_update(trajectory, values, counts, gamma):
    totals = returns([reward for state, reward in trajectory], gamma)
    seen = set()
    for (state, _), total in zip(trajectory, totals):
        if state in seen:
            continue
        seen.add(state)
        counts[state] = counts.get(state, 0) + 1
        old = values.get(state, 0.0)
        values[state] = old + (total - old) / counts[state]


if __name__ == "__main__":
    values, counts = {}, {}
    first_visit_update(episode, values, counts, 0.9)
    print(values, counts)
    assert abs(values["start"] - 6.2) < 1e-12
    assert values["cave"] == 8.0
    # 同状态第二个完整回合的回报为 3，均值变成 (6.2+3)/2。
    first_visit_update([("start", 3.0)], values, counts, 0.9)
    assert abs(values["start"] - 4.6) < 1e-12
