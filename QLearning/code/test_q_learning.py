import contextlib
import io
import unittest

from q_learning import (epsilon_probabilities, evaluate, parse_args, policy_value,
                        q_target, train, update)


class QLearningTests(unittest.TestCase):
    def test_hand_update_and_terminal_empty_actions(self):
        q = [[2.0, 1.0], [4.0, -1.0]]
        target, error = update(q, 0, 1, -1, 1, False, 0.9, 0.5)
        self.assertAlmostEqual(target, 2.6)
        self.assertAlmostEqual(error, 1.6)
        self.assertAlmostEqual(q[0][1], 1.8)
        self.assertEqual(q[0][0], 2)
        self.assertEqual(q_target(8, [], True, 0.9), 8)
        self.assertEqual(q_target(2, [10], False, 0.9), 11)

    def test_sarsa_uses_actual_next_action(self):
        q = [[0.0, 0.0], [8.0, -4.0]]
        target, _ = update(q, 0, 1, -1, 1, False, 0.9, 0.1, "sarsa", 1)
        self.assertEqual(target, -4.6)
        self.assertEqual(q_target(-1, q[1], False, 0.9), 6.2)
        with self.assertRaises(ValueError):
            update(q, 0, 1, -1, 1, False, 0.9, 0.1, "sarsa")

    def test_exploration_and_ties(self):
        self.assertEqual(epsilon_probabilities([0, 0], 0.2), [0.5, 0.5])
        probabilities = epsilon_probabilities([3, 6.2], 0.2)
        self.assertAlmostEqual(probabilities[0], 0.1)
        self.assertAlmostEqual(probabilities[1], 0.9)
        q = [[3, 6.2], [8, -4]]
        self.assertAlmostEqual(policy_value(q, 0.2, 0.9), 4.908)
        self.assertAlmostEqual(policy_value(q, 0.0, 0.9), 6.2)

    def test_full_training_and_evaluation_independence(self):
        args = parse_args(["--episodes", "3000", "--eval-episodes", "50"])
        first = train(args)
        self.assertEqual(first, train(args))
        for row, expected in zip(first[0]["q"], [[3, 6.2], [8, -4]]):
            for value, reference in zip(row, expected):
                self.assertAlmostEqual(value, reference, places=6)
        args.eval_episodes = 80
        self.assertEqual(first[0]["q"], train(args)[0]["q"])
        self.assertTrue(all(n > 0 for row in first[0]["counts"] for n in row))
        self.assertAlmostEqual(evaluate(first[0]["q"], 0, .9, 10, 0), 6.2)

    def test_gamma_zero_visit_schedule_and_validation(self):
        args = parse_args(["--gamma", "0", "--alpha-schedule", "visit", "--episodes", "1000"])
        result, _ = train(args)
        self.assertEqual(result["q"], [[3, -1], [8, -4]])
        self.assertEqual(result["analytic_greedy_value"], 3)
        for argv in (["--epsilon", "-1"], ["--alpha", "0"], ["--gamma", "inf"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(argv)


if __name__ == "__main__":
    unittest.main()
