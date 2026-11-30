"""解析值、手算备份、全策略枚举与停止边界交叉验证 DP。"""

import contextlib
import copy
import io
import itertools
import unittest

from dp import (
    action_values, bellman_residual, deterministic_policy, finite_horizon,
    iterative, linear_evaluation, make_model, parse_args, policy_control,
    sweep, uniform_policy,
)


class DPTests(unittest.TestCase):
    def test_policy_evaluation_matches_linear_system(self):
        for name in ("treasure", "career", "stochastic", "grid"):
            model = make_model(name)
            policy = uniform_policy(model)
            exact = linear_evaluation(model, policy, 0.9)["values"]
            for scheme in ("sync", "inplace"):
                result = iterative(model, 0.9, policy, scheme=scheme)
                for s in model:
                    self.assertLessEqual(abs(result["values"][s] - exact[s]),
                                         result["value_error_bound"] + 1e-12)

    def test_treasure_sync_and_reverse_inplace_hand_calculation(self):
        model = make_model("treasure")
        values = dict.fromkeys(model, 0.0)
        sync = sweep(model, values, 0.9)
        self.assertEqual(sync, {"start": 3, "cave": 8, "terminal": 0})
        fast = sweep(model, values, 0.9, scheme="inplace", order=["cave", "start"])
        self.assertAlmostEqual(fast["start"], 6.2)
        self.assertEqual(values, dict.fromkeys(model, 0.0))
        self.assertEqual(sync, sweep(model, values, 0.9, order=["cave", "start"]))

    def test_uniform_first_sweep_and_actual_residual(self):
        model = make_model("treasure")
        result = iterative(model, 0.9, uniform_policy(model))
        first = result["history"][0]
        self.assertEqual(first["values"], {"start": 1, "cave": 2, "terminal": 0})
        self.assertEqual(first["sweep_delta"], 2)
        self.assertAlmostEqual(first["residual"], 0.9)
        self.assertEqual(result["sweeps"], 2)

    def test_value_iteration_stops_on_new_value_residual(self):
        model = make_model("treasure")
        result = iterative(model, 0.9)
        self.assertEqual(result["sweeps"], 2)
        self.assertAlmostEqual(result["history"][-1]["sweep_delta"], 3.2)
        self.assertEqual(result["residual"], 0)
        self.assertEqual(result["actions"], {"start": "cave", "cave": "chest"})

    def test_exact_pi_and_mpi_match_known_solutions(self):
        for name, expected in (("treasure", {"start": 6.2, "cave": 8}),
                               ("career", {"basic": 18, "trained": 20}),
                               ("stochastic", {"start": 3.5, "cave": 5})):
            model = make_model(name)
            for m in (None, 1, 3):
                for scheme in ("sync", "inplace"):
                    result = policy_control(model, 0.9, m, scheme=scheme)
                    for s, exact in expected.items():
                        self.assertLessEqual(abs(result["values"][s] - exact),
                                             result["value_error_bound"] + 1e-12)

    def test_mpi_does_not_stop_on_early_stable_policy(self):
        result = policy_control(make_model("career"), 0.9, 1)
        first = result["history"][0]
        self.assertTrue(first["stable"])
        self.assertEqual(first["improved_actions"]["basic"], "rest")
        self.assertAlmostEqual(first["optimal_residual"], 1.8)
        self.assertEqual(result["actions"]["basic"], "invest")
        self.assertGreater(result["outer_iterations"], 3)

    def test_grid_probability_rewards_and_first_two_sweeps(self):
        model = make_model("grid")
        zero = dict.fromkeys(model, 0.0)
        q = action_values(model, zero, 0.9)
        self.assertAlmostEqual(q["0,1"]["right"], 3.8)
        self.assertAlmostEqual(q["0,1"]["up"], -0.4)
        self.assertEqual(model["0,2"], {})
        first = sweep(model, zero, 0.9)
        for s, value in {"0,0": -1, "0,1": 3.8, "0,2": 0,
                         "1,0": -1, "1,1": -1, "1,2": 3.8}.items():
            self.assertAlmostEqual(first[s], value)
        second_q = action_values(model, first, 0.9)
        self.assertAlmostEqual(second_q["0,1"]["right"], 4.052)

    def test_grid_optimum_against_all_deterministic_policies(self):
        model = make_model("grid")
        states = [s for s in model if model[s]]
        best = dict.fromkeys(model, float("-inf"))
        # 4^5=1024 个策略；独立线性评估核对所有状态的最优值。
        for choices in itertools.product(*(list(model[s]) for s in states)):
            policy = deterministic_policy(model, dict(zip(states, choices)))
            values = linear_evaluation(model, policy, 0.9)["values"]
            for s in model:
                best[s] = max(best[s], values[s])
        for result in (iterative(model, 0.9), policy_control(model, 0.9),
                       policy_control(model, 0.9, 3)):
            for s in model:
                self.assertAlmostEqual(result["extracted_policy_values"][s], best[s], places=9)

    def test_greedy_policy_loss_bound(self):
        model = make_model("grid")
        approximate = iterative(model, 0.9, tolerance=1)
        optimal = policy_control(model, 0.9)["values"]
        loss = max(abs(optimal[s] - approximate["extracted_policy_values"][s]) for s in model)
        self.assertLessEqual(loss, approximate["greedy_policy_loss_bound"] + 1e-12)
        self.assertAlmostEqual(approximate["greedy_policy_loss_bound"],
                               2 * approximate["residual"] / 0.1)

    def test_low_discount_gamma_zero_and_tie_rule(self):
        model = make_model("treasure")
        for gamma in (0, 0.3, 0.5):
            for result in (iterative(model, gamma), policy_control(model, gamma),
                           policy_control(model, gamma, 2)):
                self.assertEqual(result["actions"]["start"], "coin")
                self.assertAlmostEqual(result["values"]["start"], 3)

    def test_finite_horizon_matches_sync_vi_layers(self):
        model = make_model("career")
        layers = finite_horizon(model, 0.9, 3)["layers"]
        value = dict.fromkeys(model, 0.0)
        for h in range(1, 4):
            value = sweep(model, value, 0.9)
            self.assertEqual(value, layers[h]["values"])
        self.assertEqual([x["actions"]["basic"] for x in layers[1:]], ["rest", "rest", "invest"])
        self.assertEqual(finite_horizon(model, 1, 3)["layers"][3]["values"]["basic"], 4)

    def test_limits_and_invalid_order_are_rejected(self):
        model = make_model("career")
        for solver in (lambda: iterative(model, 0.9, max_iterations=1),
                       lambda: policy_control(model, 0.9, 1, max_iterations=1),
                       lambda: policy_control(model, 0.9, max_iterations=1)):
            with self.assertRaises(RuntimeError):
                solver()
        for order in (["basic"], ["basic", "basic"], ["basic", "missing"]):
            with self.assertRaises(ValueError):
                iterative(model, 0.9, order=order)
        for m in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                policy_control(model, 0.9, m)

    def test_input_immutability_and_accounting(self):
        model = make_model("treasure")
        policy = uniform_policy(model)
        before = copy.deepcopy((model, policy))
        result = iterative(model, 0.9, policy)
        self.assertEqual(result["state_backups"], result["sweeps"] * 2)
        self.assertEqual(result["action_expectations"], result["sweeps"] * 4)
        self.assertEqual(result["diagnostic_residual_checks"], result["sweeps"])
        pi = policy_control(model, 0.9)
        self.assertEqual(pi["linear_solves"], pi["outer_iterations"])
        policy_control(model, 0.9, 2)
        self.assertEqual((model, policy), before)

    def test_cli_domains(self):
        for argv in (["--gamma", "1"], ["--gamma", "nan"], ["--gamma", "-0.1"],
                     ["--evaluation-sweeps", "0"], ["--horizon", "-1"],
                     ["--tolerance", "0"], ["--max-iterations", "0"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(argv)
        self.assertEqual(parse_args(["--algorithm", "finite", "--gamma", "1"]).gamma, 1)


if __name__ == "__main__":
    unittest.main()
