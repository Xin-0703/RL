"""配送实战：旧策略快照、GAE、裁剪多轮更新与 KL 诊断。"""
import random
from types import SimpleNamespace
from ppo import Step, sigmoid, log_probability, freeze_batch, optimize_batch
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save


def collect(env, theta, rng):
    state, episode = env.reset(), []
    for _ in range(STATES):
        action = int(rng.random() < sigmoid(theta[state]))
        ns, reward, done = env.step(action)
        episode.append(Step(state, action, reward, ns, done, False,
                            log_probability(theta[state], action), theta[state]))
        if done:
            return tuple(episode)
        state = ns
    raise RuntimeError("incomplete PPO episode")


def run(args):
    env, rng, shuffle_rng = Delivery(args.seed), random.Random(args.seed+1), random.Random(args.seed+2)
    theta, values, curve = [0.0]*STATES, [0.0]*STATES, []
    options = SimpleNamespace(epochs=4, critic_epochs=4, minibatch_size=32,
                              clip_epsilon=0.2, actor_lr=0.1, critic_lr=0.2, target_kl=0.02)
    result = {"stage": args.stage, "optimizer_config": vars(options)}
    if args.stage == 1:
        result["episode"] = [vars(step) for step in collect(env, theta, rng)]
        return result, curve
    for i in range(1, (1 if args.stage == 2 else args.iterations)+1):
        episodes = [collect(env, theta, rng) for _ in range(64)]
        samples = freeze_batch(episodes, values[:], GAMMA, 0.95)
        if i == 1:
            result["first_frozen_sample"] = vars(samples[0])
        theta, values, info = optimize_batch(samples, theta, values, len(episodes), options, shuffle_rng)
        if i == 1 or i % 10 == 0:
            policy = [[1-sigmoid(t), sigmoid(t)] for t in theta]
            curve.append({"batch": i, "episodes": i*64, "exact_return": exact_values(policy)[0][0],
                          "mean_kl": info["mean_kl"], "inactive_fraction": info["inactive_fraction"],
                          "actor_steps": info["actor_steps"], "early_stopped": info["early_stopped"]})
    policy = [[1-sigmoid(t), sigmoid(t)] for t in theta]
    result.update(theta=theta, values=values, policy=policy, last_update=info)
    if args.stage >= 4:
        result.update(reference_values=exact_values(policy)[0], evaluation=evaluate(policy, seed=args.seed+10000))
    return result, curve


if __name__ == "__main__":
    args = arguments("PPO", 100)
    save(args, *run(args))
