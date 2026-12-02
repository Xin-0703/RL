"""配送实战：同一批旧 TD 误差协作更新 Actor 与 Critic。"""
import random
from actor_critic import Step, softmax, batch_directions, apply_updates
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save


def collect(env, logits, rng):
    state, episode = env.reset(), []
    for _ in range(STATES):
        probabilities = softmax(logits[state])
        action = sample_action(probabilities, rng)
        ns, reward, done = env.step(action)
        episode.append(Step(state, action, reward, ns, done, False, tuple(probabilities)))
        if done:
            return episode
        state = ns
    raise RuntimeError("incomplete actor-critic episode")


def run(args):
    env, rng = Delivery(args.seed), random.Random(args.seed+1)
    logits, values, curve = [[0.0, 0.0] for _ in range(STATES)], [0.0]*STATES, []
    result = {"stage": args.stage}
    if args.stage == 1:
        result["episode"] = [vars(step) for step in collect(env, logits, rng)]
        return result, curve
    for i in range(1, (1 if args.stage == 2 else args.iterations)+1):
        batch = [collect(env, logits, rng) for _ in range(64)]
        actor, critic, actor_loss, critic_loss = batch_directions(batch, values, GAMMA, "td0")
        logits, values = apply_updates(logits, values, actor, critic, 0.02, 0.5)
        if i == 1:
            result["first_direction"] = {"actor": actor, "critic": critic}
        if i == 1 or i % 10 == 0:
            policy = [softmax(row) for row in logits]
            reference = exact_values(policy)[0]
            curve.append({"batch": i, "episodes": i*64, "exact_return": reference[0],
                          "critic_rmse": (sum((values[s]-reference[s])**2 for s in range(STATES))/STATES)**0.5,
                          "actor_loss": actor_loss, "critic_loss": critic_loss})
    policy = [softmax(row) for row in logits]
    result.update(logits=logits, values=values, policy=policy)
    if args.stage >= 4:
        result.update(reference_values=exact_values(policy)[0], evaluation=evaluate(policy, seed=args.seed+10000))
    return result, curve


if __name__ == "__main__":
    args = arguments("ActorCritic", 800)
    save(args, *run(args))
