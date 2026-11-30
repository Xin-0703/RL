import contextlib
import io
import unittest

from td import (analytic_values, discounted_returns, mc_update, parse_args,
                td_target, td_update, train)


class TDTests(unittest.TestCase):
    def test_one_step_and_terminal(self):
        values = [2.0, 5.0, 100.0]
        target, error = td_update(values, 0, -1, 1, False, 0.9, 0.1)
        self.assertEqual((target, error), (3.5, 1.5))
        self.assertAlmostEqual(values[0], 2.15)
        self.assertEqual(values[1], 5)
        self.assertEqual(td_target(8, 100, True, 0.9), 8)
        self.assertEqual(td_target(2, 10, False, 0.9), 11)

    def test_mc_and_td_targets_differ(self):
        episode = [(0, 1, -1.0, 1, False), (1, 0, 8.0, 2, True)]
        values = [2.0, 5.0, 0.0]
        mc_update(values, episode, 0.9, 0.1)
        self.assertAlmostEqual(values[0], 2.42)
        self.assertAlmostEqual(values[1], 5.3)
        for actual, expected in zip(discounted_returns([0, 2, 5], 0.9), [5.85, 6.5, 5.0]):
            self.assertAlmostEqual(actual, expected)
        with self.assertRaises(ValueError):
            mc_update(values, episode[:-1], 0.9, 0.1)

    def test_random_walk_bellman_reference(self):
        exact = analytic_values("walk", 1.0)
        for s in range(1, 6):
            self.assertAlmostEqual(exact[s], s / 6)
        for gamma in (0.0, 0.9, 1.0):
            v = analytic_values("walk", gamma)
            for s in range(1, 6):
                expected = 0.5 * (gamma * v[s - 1]) + 0.5 * (
                    1 if s == 5 else gamma * v[s + 1])
                self.assertAlmostEqual(v[s], expected)

    def test_seed_repetition_and_no_policy_improvement(self):
        args = parse_args(["--episodes", "1000"])
        result, curve = train(args)
        self.assertEqual((result, curve), train(args))
        self.assertEqual(result["analytic_policy_values"], [1.9, 2.0, 0.0])
        self.assertGreater(result["counts"][1], 0)
        self.assertEqual(curve[-1]["episodes"], 1000)
        self.assertEqual(result["values"][2], 0)

    def test_invalid_cli_and_step_protection(self):
        for argv in (["--alpha", "0"], ["--gamma", "nan"], ["--p-cave", "2"], ["--episodes", "0"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(argv)
        args = parse_args(["--episodes", "1", "--max-steps", "1", "--p-cave", "1"])
        with self.assertRaises(RuntimeError):
            train(args)


if __name__ == "__main__":
    unittest.main()
