"""配送实战：冻结策略采样，REINFORCE 与历史基线。"""
import random
from reinforce import Step, Episode, softmax, batch_gradient, update_logits, HistoricalBaseline, returns
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save


def collect(env, logits, rng):
    state, steps = env.reset(), []
    for _ in range(STATES):
        probabilities = softmax(logits[state])
        action = sample_action(probabilities, rng)
        ns, reward, done = env.step(action)
        steps.append(Step(state, action, reward, tuple(probabilities)))
        if done:
            return Episode(tuple(steps))
        state = ns
    raise RuntimeError("incomplete policy-gradient episode")


def run(args):
    env, rng = Delivery(args.seed), random.Random(args.seed+1)
    logits, baseline, curve = [[0.0, 0.0] for _ in range(STATES)], HistoricalBaseline(STATES), []
    result = {"stage": args.stage}
    if args.stage == 1:
        episode = collect(env, logits, rng)
        result["episode"] = [vars(step) for step in episode.steps]
        result["returns"] = returns(episode, GAMMA)
        return result, curve
    for i in range(1, (1 if args.stage == 2 else args.iterations)+1):
        batch = [collect(env, logits, rng) for _ in range(64)]
        direction = batch_gradient(batch, GAMMA, baseline.values[:])
        logits = update_logits(logits, direction, 0.1)
        # 当前样本先用于 Actor，然后才拟合基线，供下一批使用。
        baseline.fit_after_batch(batch, GAMMA)
        if i == 1:
            result["first_direction"] = direction
        if i == 1 or i % 10 == 0:
            curve.append({"batch": i, "episodes": i*64,
                          "exact_return": exact_values([softmax(row) for row in logits])[0][0]})
    policy = [softmax(row) for row in logits]
    result.update(logits=logits, policy=policy, baseline=baseline.values)
    if args.stage >= 4:
        result["evaluation"] = evaluate(policy, seed=args.seed+10000)
    return result, curve


if __name__ == "__main__":
    args = arguments("PolicyGradient", 400)
    save(args, *run(args))
