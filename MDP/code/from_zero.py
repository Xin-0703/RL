"""从零：用字典描述 MDP，再评估一次固定策略动作价值。"""
# 模型与算法分开：每个动作对应 (概率, 下一状态, 奖励) 列表。
model = {
    "start": {"coin": [(1.0, "end", 3.0)], "cave": [(1.0, "cave", -1.0)]},
    "cave": {"chest": [(1.0, "end", 8.0)], "trap": [(1.0, "end", -4.0)]},
    "end": {},
}


def action_value(outcomes, values, gamma):
    total = 0.0
    for probability, next_state, reward in outcomes:
        total += probability * (reward + gamma * values[next_state])
    return total


if __name__ == "__main__":
    values = {"start": 0.0, "cave": 2.0, "end": 0.0}
    coin = action_value(model["start"]["coin"], values, 0.9)
    cave = action_value(model["start"]["cave"], values, 0.9)
    start_value = 0.5 * coin + 0.5 * cave
    print({"coin_Q": coin, "cave_Q": cave, "uniform_start_V": start_value})
    assert abs(start_value - 1.9) < 1e-12
