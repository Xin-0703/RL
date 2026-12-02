"""配送实战：在线交互、经验回放、非线性 Q 网络与独立评价。"""
import random
import torch
from train import QNetwork, ReplayBuffer, Config, optimize, select_action
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save


def observation(state):
    return [float(state == i) for i in range(STATES)]


def network_policy(online):
    with torch.no_grad():
        q = online(torch.eye(STATES)).tolist()
    actions = [max(range(2), key=lambda a: row[a]) for row in q]
    return q, [[float(a == best) for a in (0, 1)] for best in actions]


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    env, rng = Delivery(args.seed), random.Random(args.seed+1)
    online, target = QNetwork(STATES, 2), QNetwork(STATES, 2)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=0.001)
    replay = ReplayBuffer(5000, args.seed+2)
    config = Config(gamma=GAMMA, batch_size=32)
    result, curve = {"stage": args.stage}, []
    if args.stage == 1:
        result["observation"] = observation(0)
        result["transition"] = [0, 1, *env.step(1)]
        return result, curve
    state, updates, total_steps, last_loss = env.reset(), 0, 0, None
    # 第 2 阶段只收集一个 batch 并反传一次；第 3/4 阶段持续交互。
    steps = config.batch_size if args.stage == 2 else args.iterations
    for step in range(1, steps+1):
        epsilon = max(0.1, 1.0-step/4000)
        action = select_action(online, observation(state), epsilon, 2, rng)
        ns, reward, done = env.step(action)
        replay.add(observation(state), action, reward, observation(ns), done)
        if len(replay) >= config.batch_size:
            last_loss = optimize(online, target, optimizer, replay, config)
            updates += 1
            if updates % 100 == 0:
                target.load_state_dict(online.state_dict())
        state = env.reset() if done else ns
        total_steps = step
        if step == config.batch_size or step % 250 == 0:
            q, policy = network_policy(online)
            curve.append({"environment_steps": step, "updates": updates, "loss": last_loss,
                          "epsilon": epsilon, "exact_greedy_return": exact_values(policy)[0][0]})
    q, policy = network_policy(online)
    result.update(q=q, policy=policy, environment_steps=total_steps, updates=updates,
                  replay_size=len(replay), last_loss=last_loss)
    if args.stage >= 4:
        result.update(reference_q=exact_values()[1], evaluation=evaluate(policy, seed=args.seed+10000))
        args.output.mkdir(parents=True, exist_ok=True)
        torch.save(online.state_dict(), args.output / "model.pt")
    return result, curve


if __name__ == "__main__":
    args = arguments("DQN", 8000)
    save(args, *run(args))
