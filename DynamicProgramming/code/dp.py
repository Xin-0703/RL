"""已知有限模型的动态规划：评估、PI、VI、修改 PI 与有限时域。

Python 3.10+ 标准库。复用本仓库 MDP 的模型定义与线性方程求解，
本章实现可追踪的同步/原地备份和控制循环。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

# 从当前文件位置定位上一章，不依赖运行时工作目录或第三方安装。
MDP_CODE = Path(__file__).resolve().parents[2] / "MDP" / "code"
sys.path.insert(0, str(MDP_CODE))
from mdp import (  # noqa: E402
    Outcome, action_values, bellman_residual, deterministic_policy,
    finite_horizon, greedy_actions, initial_policy, linear_evaluation,
    make_model as make_mdp_model, model_description, uniform_policy,
    validate_gamma, validate_iterations, validate_model, validate_policy,
)


def make_model(name):
    if name != "grid":
        return make_mdp_model(name)
    # 2 行 3 列；右上角为终点。碰墙留在原地，每步 -1，进入终点 +5。
    # 动作执行概率：意图方向 0.8，左右侧方向各 0.1。
    directions = [("up", -1, 0), ("right", 0, 1),
                  ("down", 1, 0), ("left", 0, -1)]
    model = {f"{r},{c}": {} for r in range(2) for c in range(3)}
    for r in range(2):
        for c in range(3):
            state = f"{r},{c}"
            if state == "0,2":
                continue
            for i, (action, _, _) in enumerate(directions):
                outcomes = []
                for probability, index in ((0.8, i), (0.1, (i - 1) % 4),
                                            (0.1, (i + 1) % 4)):
                    _, dr, dc = directions[index]
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < 2 and 0 <= nc < 3):
                        nr, nc = r, c
                    next_state = f"{nr},{nc}"
                    outcomes.append(Outcome(probability, next_state,
                                            5.0 if next_state == "0,2" else -1.0))
                model[state][action] = outcomes
    validate_model(model)
    return model


def check_inputs(model, gamma, tolerance, max_iterations, scheme, order):
    validate_model(model)
    validate_gamma(gamma)
    validate_iterations(tolerance, max_iterations)
    if scheme not in ("sync", "inplace"):
        raise ValueError("scheme must be sync or inplace")
    expected = [s for s, actions in model.items() if actions]
    if len(order) != len(expected) or set(order) != set(expected):
        raise ValueError("order must contain every decision state exactly once")


def one_state_backup(model, state, values, gamma, policy=None):
    # 完整模型期望：先对每个动作的所有结果求和，再对动作平均或取 max。
    q = {a: sum(o.probability * (o.reward + gamma * (
        values[o.next_state] if model[o.next_state] else 0.0
    )) for o in outcomes) for a, outcomes in model[state].items()}
    if not q:
        return 0.0
    return (max(q.values()) if policy is None else
            sum(policy[state][a] * value for a, value in q.items()))


def sweep(model, values, gamma, policy=None, scheme="sync", order=None):
    """返回新字典，不修改输入。原地指本轮内部使用已写入的新值。"""
    order = list(order) if order is not None else [s for s in model if model[s]]
    updated = {s: values[s] if model[s] else 0.0 for s in model}
    source = values if scheme == "sync" else updated
    for state in order:
        updated[state] = one_state_backup(model, state, source, gamma, policy)
    return updated


def action_work(model, policy=None):
    # 当前实现连概率为零的合法动作也遍历，所以工作量按实际循环计。
    return sum(len(actions) for actions in model.values())


def iterative(model, gamma, policy=None, tolerance=1e-10,
              max_iterations=100000, scheme="sync", order=None):
    order = list(order) if order is not None else [s for s in model if model[s]]
    check_inputs(model, gamma, tolerance, max_iterations, scheme, order)
    if policy is not None:
        validate_policy(model, policy)
    values, history = dict.fromkeys(model, 0.0), []
    for iteration in range(1, max_iterations + 1):
        old = values
        values = sweep(model, old, gamma, policy, scheme, order)
        delta = max(abs(values[s] - old[s]) for s in model)
        # 额外完整备份计算返回值的真实残差；不把 delta 当作 residual。
        residual = bellman_residual(model, values, gamma, policy)
        history.append({"iteration": iteration, "sweep_delta": delta,
                        "residual": residual, "values": values.copy()})
        if residual <= tolerance:
            result = {"values": values, "sweeps": iteration,
                      "state_backups": iteration * len(order),
                      "action_expectations": iteration * action_work(model),
                      "diagnostic_residual_checks": iteration,
                      "residual": residual, "value_error_bound": residual / (1 - gamma),
                      "history": history}
            if policy is None:
                result.update(extract_and_check(model, values, gamma))
            return result
    raise RuntimeError("iteration limit reached without satisfying residual tolerance")


def extract_and_check(model, values, gamma):
    actions = greedy_actions(model, values, gamma)
    evaluation = linear_evaluation(model, deterministic_policy(model, actions), gamma)
    rho = bellman_residual(model, values, gamma)
    return {"actions": actions, "q_values": action_values(model, values, gamma),
            "extracted_policy_values": evaluation["values"],
            "extracted_policy_residual": evaluation["residual"],
            # 对 greedy π，TπV=T*V，所以两项残差均为 rho。
            "greedy_policy_loss_bound": 2 * rho / (1 - gamma)}


def policy_control(model, gamma, evaluation_sweeps=None, tolerance=1e-10,
                   max_iterations=100000, scheme="sync", order=None):
    """evaluation_sweeps=None: 精确 PI；正整数: 修改策略迭代。

    修改 PI 不因策略暂时不变就停止，必须满足最优残差。
    """
    order = list(order) if order is not None else [s for s in model if model[s]]
    check_inputs(model, gamma, tolerance, max_iterations, scheme, order)
    if evaluation_sweeps is not None and (
            not isinstance(evaluation_sweeps, int) or evaluation_sweeps <= 0):
        raise ValueError("evaluation_sweeps must be a positive integer or None")
    policy, values = initial_policy(model), dict.fromkeys(model, 0.0)
    history, backups, sweeps = [], 0, 0
    for iteration in range(1, max_iterations + 1):
        evaluated_actions = {s: max(p, key=p.get) for s, p in policy.items()}
        if evaluation_sweeps is None:
            evaluation = linear_evaluation(model, policy, gamma)
            values = evaluation["values"]
        else:
            for _ in range(evaluation_sweeps):
                values = sweep(model, values, gamma, policy, scheme, order)
                sweeps += 1
                backups += len(order)
        actions = greedy_actions(model, values, gamma)
        improved = deterministic_policy(model, actions)
        stable = improved == policy
        residual = bellman_residual(model, values, gamma)
        history.append({"iteration": iteration, "evaluated_actions": evaluated_actions,
                        "values": values.copy(), "improved_actions": actions,
                        "stable": stable, "optimal_residual": residual})
        # 精确 PI 要求稳定；修改 PI 只以实际最优残差认证近似最优。
        if (evaluation_sweeps is not None or stable) and residual <= tolerance:
            result = {"values": values, "outer_iterations": iteration,
                      "evaluation_sweeps": sweeps, "evaluation_state_backups": backups,
                      "evaluation_action_expectations": sweeps * action_work(model),
                      "linear_solves": iteration if evaluation_sweeps is None else 0,
                      "improvement_passes": iteration,
                      "diagnostic_residual_checks": iteration,
                      "optimal_residual": residual,
                      "value_error_bound": residual / (1 - gamma), "history": history}
            result.update(extract_and_check(model, values, gamma))
            return result
        if evaluation_sweeps is None and stable:
            raise RuntimeError("exact PI stable but numerical residual exceeds tolerance")
        policy = improved
    raise RuntimeError("policy control did not satisfy stopping criteria")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", choices=("treasure", "career", "stochastic", "grid"), default="treasure")
    p.add_argument("--algorithm", choices=("all", "evaluate", "value", "policy", "modified", "finite"), default="all")
    p.add_argument("--scheme", choices=("sync", "inplace"), default="sync")
    p.add_argument("--reverse-order", action="store_true")
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--tolerance", type=float, default=1e-10)
    p.add_argument("--max-iterations", type=int, default=100000)
    p.add_argument("--evaluation-sweeps", type=int, default=3)
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    try:
        validate_gamma(args.gamma, finite=args.algorithm == "finite")
        validate_iterations(args.tolerance, args.max_iterations)
        if args.evaluation_sweeps <= 0 or args.horizon < 0:
            raise ValueError("evaluation-sweeps must be positive; horizon must be nonnegative")
    except ValueError as exc:
        p.error(str(exc))
    if args.output is None:
        args.output = Path("runs") / "dp" / f"{args.env}_{args.algorithm}_{args.scheme}"
    return args


def main(argv=None):
    args = parse_args(argv)
    model = make_model(args.env)
    order = [s for s in model if model[s]]
    if args.reverse_order:
        order.reverse()
    config = dict(vars(args), output=str(args.output), state_order=order)
    options = dict(gamma=args.gamma, tolerance=args.tolerance,
                   max_iterations=args.max_iterations, scheme=args.scheme, order=order)
    result = {"env": args.env, "gamma": args.gamma, "model": model_description(model)}
    if args.algorithm in ("all", "evaluate"):
        policy = uniform_policy(model)
        result["evaluation"] = {"policy": policy,
            "iterative": iterative(model, policy=policy, **options),
            "linear": linear_evaluation(model, policy, args.gamma)}
    if args.algorithm in ("all", "value"):
        result["value_iteration"] = iterative(model, **options)
    if args.algorithm in ("all", "policy"):
        result["policy_iteration"] = policy_control(model, **options)
    if args.algorithm in ("all", "modified"):
        result["modified_policy_iteration"] = policy_control(
            model, evaluation_sweeps=args.evaluation_sweeps, **options)
    if args.algorithm in ("all", "finite"):
        result["finite_horizon"] = finite_horizon(model, args.gamma, args.horizon)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("config.json", config), ("result.json", result)):
        (args.output / name).write_text(json.dumps(data, ensure_ascii=False,
            indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # CSV 汇总每算法迭代，完整价值与策略轨迹保留在 JSON。
    rows = []
    for name, item in result.items():
        if name == "evaluation":
            item = item["iterative"]
        if not isinstance(item, dict) or "history" not in item:
            continue
        for entry in item["history"]:
            rows.append({"algorithm": name, "iteration": entry["iteration"],
                         "residual": entry.get("residual", entry.get("optimal_residual")),
                         "sweep_delta": entry.get("sweep_delta", "")})
    if rows:
        with (args.output / "iterations.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for name, item in result.items():
        if name in ("model", "env", "gamma"):
            continue
        if name == "evaluation":
            item = item["iterative"]
        print(name, json.dumps({k: v for k, v in item.items()
              if k not in ("history", "q_values", "layers")}, ensure_ascii=False))
    print(f"Saved to {args.output.resolve()}")
    return result


if __name__ == "__main__":
    main()
