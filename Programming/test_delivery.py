"""配送任务的独立边界、解析值和评估随机数检查。"""
import random
import unittest

from delivery import Delivery, GAMMA, STATES, TERMINAL, evaluate, exact_values, outcomes


class DeliveryTests(unittest.TestCase):
    def test_probabilities_and_natural_termination(self):
        for state in range(STATES):
            for action in (0, 1):
                transitions = outcomes(state, action)
                self.assertAlmostEqual(sum(row[0] for row in transitions), 1)
                for _, ns, _, done in transitions:
                    self.assertEqual(done, ns == TERMINAL)
                    if not done:
                        self.assertEqual(ns, state + 1)
        env = Delivery(0)
        for _ in range(100):
            env.reset()
            for length in range(1, 4):
                _, _, done = env.step(1)
                if done:
                    break
            self.assertTrue(done)
        with self.assertRaises(ValueError):
            env.step(1)

    def test_hand_computed_optimum_and_fixed_policy(self):
        values, q = exact_values()
        expected = [2.33206375, 3.46675, 4.95, 0]
        for actual, reference in zip(values, expected):
            self.assertAlmostEqual(actual, reference)
        for row in q:
            self.assertEqual(row[0], 1)
            self.assertGreater(row[1], row[0])
        uniform, _ = exact_values([[0.5, 0.5]]*3)
        for actual, reference in zip(uniform, [0.90531109375, 1.4779375, 2.975, 0]):
            self.assertAlmostEqual(actual, reference)

    def test_sampled_expectation_and_evaluation_isolation(self):
        env, rng = Delivery(17), random.Random(23)
        env_state, action_state = env.rng.getstate(), rng.getstate()
        policy = [[0, 1]]*3
        first = evaluate(policy, episodes=20000, seed=42)
        self.assertEqual(first, evaluate(policy, episodes=20000, seed=42))
        self.assertLess(abs(first["sampled_return"]-first["exact_return"]),
                        5*first["standard_error"])
        self.assertEqual(env_state, env.rng.getstate())
        self.assertEqual(action_state, rng.getstate())
        self.assertEqual(evaluate([[1, 0]]*3)["sampled_return"], 1)


if __name__ == "__main__":
    unittest.main()
