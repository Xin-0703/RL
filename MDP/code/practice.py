"""配送实战：从状态动作表到固定策略的精确价值。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save


def build_model():
    # 明确加入终点，但终点没有可执行动作。
    return {s: {a: outcomes(s, a) for a in (0, 1)} if s < STATES else {}
            for s in range(STATES + 1)}


def action_value(model, state, action, values):
    return sum(p * (r + (0 if done else GAMMA * values[ns]))
               for p, ns, r, done in model[state][action])


def policy_evaluation(model, policy):
    values = [0.0] * len(model)
    for s in reversed(range(STATES)):
        values[s] = sum(policy[s][a] * action_value(model, s, a, values) for a in (0, 1))
    return values


def run(args):
    model, policy = build_model(), [[0.5, 0.5] for _ in range(STATES)]
    result = {"stage": args.stage, "model": model}
    if args.stage >= 2:
        result["last_station_q"] = [action_value(model, 2, a, [0.0]*4) for a in (0, 1)]
    if args.stage >= 3:
        result["uniform_values"] = policy_evaluation(model, policy)
    if args.stage >= 4:
        result["evaluation"] = evaluate(policy, seed=args.seed + 10000)
    return result, []


if __name__ == "__main__":
    args = arguments("MDP", 1)
    save(args, *run(args))
