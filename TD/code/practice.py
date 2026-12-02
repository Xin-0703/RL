"""配送实战：固定均匀策略，每步在线 TD(0) 预测。"""
import random
from td import td_update
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save


def run(args):
    env, rng = Delivery(args.seed), random.Random(args.seed + 1)
    values, counts, curve = [0.0]*4, [0]*4, []
    result = {"stage": args.stage}
    if args.stage == 1:
        state = env.reset()
        result["transition"] = [state, 1, *env.step(1)]
        return result, curve
    reference = exact_values([[0.5, 0.5]]*STATES)[0]
    for i in range(1, (1 if args.stage == 2 else args.iterations) + 1):
        state = env.reset()
        for t in range(STATES):
            action = rng.randrange(2)
            ns, reward, done = env.step(action)
            counts[state] += 1
            alpha = 1 / counts[state]
            target, error = td_update(values, state, reward, ns, done, GAMMA, alpha)
            if i == 1 and t == 0:
                result["first_update"] = {"state": state, "reward": reward,
                                          "target": target, "error": error, "alpha": alpha}
            if done:
                break
            state = ns
        if i == 1 or i % 100 == 0:
            curve.append({"episode": i, "v0": values[0],
                          "rmse": (sum((values[s]-reference[s])**2 for s in range(STATES))/STATES)**0.5})
    result.update(values=values, counts=counts)
    if args.stage >= 4:
        result.update(reference=reference, evaluation=evaluate([[0.5, 0.5]]*STATES, seed=args.seed+10000))
    return result, curve


if __name__ == "__main__":
    args = arguments("TD", 30000)
    save(args, *run(args))
