"""三站配送教学环境：标准库；模型只供规划和训练后诊断。"""
import random

STATES, TERMINAL, GAMMA = 3, 3, 0.9


def outcomes(state, action):
    if state not in range(STATES) or action not in (0, 1):
        raise ValueError("nonterminal state and action 0/1 required")
    if action == 0:  # 接受本站保底订单，结束本轮。
        return [(1.0, TERMINAL, 1.0, True)]
    last = state == STATES - 1
    return [(0.85, TERMINAL if last else state + 1,
             6.0 if last else -0.2, last),
            (0.15, TERMINAL, -1.0, True)]


class Delivery:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.state = 0

    def reset(self):
        self.state = 0
        return self.state

    def step(self, action):
        choices = outcomes(self.state, action)
        draw, cumulative = self.rng.random(), 0.0
        for probability, next_state, reward, terminated in choices:
            cumulative += probability
            if draw < cumulative:
                self.state = next_state
                return next_state, reward, terminated
        raise RuntimeError("invalid transition probabilities")


def exact_values(policy=None):
    """反向归纳；policy=None 求最优值，否则评价每状态的动作概率。"""
    values, q = [0.0] * (STATES + 1), [[0.0, 0.0] for _ in range(STATES)]
    for state in reversed(range(STATES)):
        for action in (0, 1):
            q[state][action] = sum(p * (r + (0 if done else GAMMA * values[ns]))
                                   for p, ns, r, done in outcomes(state, action))
        values[state] = (max(q[state]) if policy is None else
                         sum(p * value for p, value in zip(policy[state], q[state])))
    return values, q


def sample_action(probabilities, rng):
    return int(rng.random() >= probabilities[0])


def evaluate(policy, episodes=2000, seed=10000):
    """独立环境和动作 RNG，不消耗训练随机数；回报从起点折扣。"""
    env, rng = Delivery(seed), random.Random(seed + 1)
    totals, first_trace = [], []
    for index in range(episodes):
        state, total, discount = env.reset(), 0.0, 1.0
        for _ in range(STATES):
            action = sample_action(policy[state], rng)
            ns, reward, done = env.step(action)
            if index == 0:
                first_trace.append([state, action, reward, ns, done])
            total += discount * reward
            if done:
                break
            state, discount = ns, discount * GAMMA
        else:
            raise RuntimeError("delivery episode did not terminate")
        totals.append(total)
    mean = sum(totals) / episodes
    variance = sum((x - mean)**2 for x in totals) / max(1, episodes - 1)
    return {"sampled_return": mean, "standard_error": (variance / episodes)**0.5,
            "exact_return": exact_values(policy)[0][0], "first_trace": first_trace}
