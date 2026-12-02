"""配送实战：epsilon-greedy 采样，Q-learning 学最优配送路线。"""
import random
from q_learning import choose_action, epsilon_probabilities, update
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save


def run(args):
    env, rng = Delivery(args.seed), random.Random(args.seed+1)
    q, counts, curve = [[0.0, 0.0] for _ in range(STATES)], [[0, 0] for _ in range(STATES)], []
    result = {"stage": args.stage}
    if args.stage == 1:
        result["transition"] = [0, 1, *env.step(1)]
        return result, curve
    for i in range(1, (1 if args.stage == 2 else args.iterations) + 1):
        state = env.reset()
        for t in range(STATES):
            action = choose_action(q[state], 0.3, rng)
            ns, reward, done = env.step(action)
            counts[state][action] += 1
            alpha = counts[state][action] ** -0.6
            target, error = update(q, state, action, reward, ns, done, GAMMA, alpha)
            if i == 1 and t == 0:
                result["first_update"] = {"target": target, "error": error, "alpha": alpha}
            if done:
                break
            state = ns
        if i == 1 or i % 100 == 0:
            policy = [epsilon_probabilities(row, 0) for row in q]
            curve.append({"episode": i, "greedy_return": exact_values(policy)[0][0]})
    result.update(q=q, counts=counts)
    if args.stage >= 4:
        greedy = [epsilon_probabilities(row, 0) for row in q]
        behavior = [epsilon_probabilities(row, 0.3) for row in q]
        result.update(reference_q=exact_values()[1], greedy_policy=greedy,
                      evaluation=evaluate(greedy, seed=args.seed+10000),
                      behavior_evaluation=evaluate(behavior, seed=args.seed+20000))
    return result, curve


if __name__ == "__main__":
    args = arguments("QLearning", 30000)
    save(args, *run(args))
