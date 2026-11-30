"""从零：从零价值同步进行两轮 VI，看奖励逐层传播。"""
model = {
    "start": {"coin": [(1.0, "end", 3.0)], "cave": [(1.0, "cave", -1.0)]},
    "cave": {"chest": [(1.0, "end", 8.0)], "trap": [(1.0, "end", -4.0)]},
    "end": {},
}


def sweep(old, gamma):
    new = {}
    for state, actions in model.items():
        if not actions:
            new[state] = 0.0
            continue
        candidates = []
        for outcomes in actions.values():
            candidates.append(sum(p * (r + gamma * old[s1]) for p, s1, r in outcomes))
        new[state] = max(candidates)
    return new


if __name__ == "__main__":
    values = dict.fromkeys(model, 0.0)
    for iteration in range(1, 3):
        values = sweep(values, 0.9)  # 所有状态读取整轮旧值。
        print(iteration, values)
    assert abs(values["start"] - 6.2) < 1e-12
    assert sweep(values, 0.9) == values
