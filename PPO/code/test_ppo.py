"""裁剪分支、有限差分、冻结数据、GAE 边界、多轮训练与评价独立性。"""

import contextlib
import io
import math
import random
import unittest

from ppo import (Sample, Step, actor_direction, analytic_values, clipped_term,
                 critic_direction, diagnostics, evaluate, freeze_batch, gae,
                 log_probability, minibatches, optimize_batch, parse_args,
                 sample_episode, sigmoid, train)


def sample(action, advantage, old_p=0.5, weight=1.0, target=0.0, state=0):
    theta = math.log(old_p / (1 - old_p))
    return Sample(state, action, log_probability(theta, action), theta,
                  advantage, target, weight)


class PPOTests(unittest.TestCase):
    def test_four_clipping_cases(self):
        for ratio, advantage, value, coefficient in (
                (1.3, 2, 2.4, 0), (0.7, 2, 1.4, 1.4),
                (0.7, -2, -1.6, 0), (1.3, -2, -2.6, -2.6)):
            actual = clipped_term(ratio, advantage, 0.2)
            self.assertAlmostEqual(actual[0], value)
            self.assertAlmostEqual(actual[1], coefficient)
        self.assertEqual(clipped_term(1.2, 2, 0.2)[1], 0.0)
        self.assertEqual(clipped_term(0.8, -2, 0.2)[1], 0.0)

    def test_gradient_finite_differences_all_branches(self):
        h = 1e-6
        for advantage in (-2.0, 2.0):
            for p in (0.3, 0.5, 0.7):
                theta = math.log(p / (1 - p))
                for action in (0, 1):
                    samples = (sample(action, advantage, weight=0.9),)
                    _, direction = actor_direction(samples, [theta], 1, 0.2)
                    plus = actor_direction(samples, [theta + h], 1, 0.2)[0]
                    minus = actor_direction(samples, [theta - h], 1, 0.2)[0]
                    self.assertAlmostEqual(direction[0], (plus - minus) / (2 * h), places=8)

    def test_policy_gradient_at_old_and_minibatch_scale(self):
        samples = (sample(0, -1), sample(1, 1), sample(1, 2, weight=0.9))
        objective, full = actor_direction(samples, [0.0], 2, 0.2)
        self.assertAlmostEqual(objective, 0.9)
        self.assertAlmostEqual(full[0], 0.95)
        # 对均匀单样本小批的方向取精确平均，应等于完整批次方向。
        singles = [actor_direction((s,), [0.0], 2, 0.2, len(samples))[1][0] for s in samples]
        self.assertAlmostEqual(sum(singles) / len(singles), full[0])

    def test_gae_example_and_mc_limit(self):
        steps = (Step(0, 0, 0, 1, False, False, 0, 0),
                 Step(1, 0, 2, 2, False, False, 0, 0),
                 Step(2, 0, 5, 0, True, False, 0, 0))
        actual = gae(steps, [1, 3, 4], 0.9, 0.8)
        for a, b in zip(actual, [4.0904, 3.32, 1]):
            self.assertAlmostEqual(a, b)
        frozen = freeze_batch((steps,), [1, 3, 4], 0.9, 0.8)
        for s, target in zip(frozen, [5.0904, 6.32, 5]):
            self.assertAlmostEqual(s.value_target, target)
        for a, b in zip(gae(steps, [1, 3, 4], 0.9, 1.0), [4.85, 3.5, 1]):
            self.assertAlmostEqual(a, b)
        self.assertEqual(gae(steps, [1, 3, 4], 0.9, 0.0)[-1], 1)

    def test_terminal_truncation_and_no_cross_reset(self):
        for terminal, truncated, expected in ((True, False, -1), (False, True, 8)):
            first = Step(0, 0, 2, 1, terminal, truncated, 0, 0)
            self.assertAlmostEqual(gae((first,), [3, 10], 0.9, 0.95)[0], expected)
            unrelated = Step(0, 0, 100, 0, True, False, 0, 0)
            self.assertAlmostEqual(gae((first, unrelated), [3, 10], 0.9, 0.95)[0], expected)

    def test_clipping_is_not_kl_constraint(self):
        samples = (sample(0, -1), sample(1, 1))
        old_theta, old_values = [0.0], [0.0]
        args = parse_args(["--actor-lr", "20", "--epochs", "1",
                           "--target-kl", "0", "--critic-epochs", "1"])
        new, _, _ = optimize_batch(samples, old_theta, old_values, 2, args, random.Random(0))
        stats = diagnostics(samples, new, 2, 0.2)
        self.assertGreater(stats["mean_kl"], 1.0)
        self.assertGreater(sigmoid(new[0]) / 0.5, 1.2)
        self.assertEqual(actor_direction(samples, new, 2, 0.2)[1], [0.0])
        self.assertEqual(old_theta, [0.0])
        self.assertEqual(old_values, [0.0])

    def test_exact_kl_and_clip_fraction_are_different(self):
        candidate = [math.log(0.65 / 0.35)]
        stats = diagnostics((sample(1, 2), sample(0, 2)), candidate, 2, 0.2)
        self.assertAlmostEqual(stats["mean_kl"], 0.5 * math.log(0.5 / 0.65)
                               + 0.5 * math.log(0.5 / 0.35))
        self.assertEqual(stats["clip_fraction"], 1.0)
        self.assertEqual(stats["inactive_fraction"], 0.5)

    def test_frozen_old_probability_and_targets(self):
        rng = random.Random(7)
        theta, values = [0.0, 0.0], [2.0, 5.0]
        episodes = tuple(sample_episode("treasure", theta, rng) for _ in range(16))
        frozen = freeze_batch(episodes, values, 0.9, 0.95)
        snapshot = tuple(frozen)
        args = parse_args(["--epochs", "4", "--target-kl", "0"])
        optimized, _, info = optimize_batch(frozen, theta, values, 16, args, random.Random(3))
        self.assertNotEqual(optimized, theta)
        self.assertEqual(frozen, snapshot)
        self.assertEqual(theta, [0.0, 0.0])
        self.assertEqual(values, [2.0, 5.0])
        self.assertGreater(info["actor_steps"], 1)
        self.assertTrue(all(s.old_log_prob == log_probability(0.0, s.action) for s in frozen))

    def test_kl_stop_keeps_crossing_step_and_trains_critic(self):
        samples = (sample(0, -1, target=2), sample(1, 1, target=2))
        args = parse_args(["--actor-lr", "2", "--target-kl", "0.00001", "--epochs", "6"])
        new, values, info = optimize_batch(samples, [0.0], [0.0], 2, args, random.Random(0))
        self.assertEqual(info["actor_steps"], 1)
        self.assertTrue(info["early_stopped"])
        self.assertGreater(info["mean_kl"], args.target_kl)
        self.assertNotEqual(new, [0.0])
        self.assertGreater(values[0], 0)

    def test_critic_loss_and_remainder_minibatch(self):
        samples = tuple(sample(i % 2, 1, target=i) for i in range(5))
        parts = list(minibatches(samples, 2, random.Random(0)))
        self.assertEqual([len(part) for part in parts], [2, 2, 1])
        self.assertCountEqual([s for part in parts for s in part], samples)
        loss, direction = critic_direction((sample(0, 1, target=3),), [1.0])
        self.assertEqual(loss, 2)
        self.assertEqual(direction, [2])

    def test_stable_log_probs_invalid_cli(self):
        self.assertEqual(log_probability(1000, 0), -1000)
        self.assertEqual(log_probability(-1000, 1), -1000)
        for argv in (["--gamma", "nan"], ["--clip-epsilon", "1"], ["--episodes", "0"],
                     ["--gae-lambda", "-1"], ["--actor-lr", "inf"], ["--target-kl", "-1"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(argv)

    def test_deterministic_train_last_batch_and_independent_eval(self):
        args = parse_args(["--episodes", "65", "--batch-size", "32", "--eval-episodes", "40"])
        first = train(args)
        self.assertEqual(first, train(args))
        self.assertEqual(first[0]["updates"], 3)
        self.assertEqual(first[1][-1]["episodes"], 65)
        args.eval_episodes = 70
        second = train(args)
        self.assertEqual(first[0]["theta"], second[0]["theta"])
        self.assertEqual(first[1], second[1])
        theta = [0.0, 0.0]
        evaluate("treasure", theta, 0.9, 40, 1)
        self.assertEqual(theta, [0.0, 0.0])
        self.assertEqual(analytic_values("treasure", theta, 0.9), [1.9, 2.0])


if __name__ == "__main__":
    unittest.main()
