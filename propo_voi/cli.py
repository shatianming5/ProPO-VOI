from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
import unittest
from pathlib import Path
from .algos import ProPOAgent, ProPOVOIAgent, ReActAgent, build_grpo_batch, build_ppo_batch
from .data.pipeline import main as data_main
from .envs import HiddenBitEnv
from .envs.external_driver import SubprocessJSONLDriver, load_python_driver
from .envs.webarena_env import MockWebArenaDriver
from .envs.workarena_env import MockWorkArenaDriver
from .monitoring import create_run, run_unittest
from .rollout import rollout_episode
from .pipelines import (
    Text2SQLEvalConfig,
    Text2SQLTrainVOIConfig,
    WebArenaEvalConfig,
    WebArenaTrainVOIConfig,
    WorkArenaEvalConfig,
    WorkArenaTrainVOIConfig,
    evaluate_text2sql,
    evaluate_webarena,
    evaluate_workarena,
    train_voi_text2sql,
    train_voi_webarena,
    train_voi_workarena,
)
from .train import (
    GRPOTrainConfig,
    PPOTrainConfig,
    evaluate_hidden_bit_policy,
    save_checkpoint,
    train_grpo_hidden_bit,
    train_ppo_hidden_bit,
)

from .llm import MockLLM, OpenAIChatLLM
from .models import LogisticRegression


def _cmd_rollout(args: argparse.Namespace) -> int:
    env = HiddenBitEnv(probe_cost=float(args.probe_cost), seed=int(args.seed))

    if args.algo == "propo_voi":
        agent = ProPOVOIAgent(env=env, voi_threshold=float(args.threshold))
    elif args.algo == "propo":
        agent = ProPOAgent(env=env, entropy_threshold_bits=float(args.threshold))
    elif args.algo == "react":
        def model(_prompt: str) -> str:
            lines = _prompt.splitlines()
            obs_line = next((ln for ln in reversed(lines) if ln.strip().startswith("{")), "")
            if "None" in obs_line:
                return "Thought: need info\nAction: peek()"
            match = re.search(r"revealed_bit['\"]?\s*:\s*(0|1)", obs_line)
            guess = match.group(1) if match else "0"
            return f"Action: guess({guess})"

        agent = ReActAgent(model=model)
    else:
        raise ValueError(f"Unknown algo: {args.algo}")

    episodes = []
    for _ in range(int(args.episodes)):
        ep, stats = rollout_episode(env=env, agent=agent, max_steps=int(args.max_steps))
        episodes.append(ep)
        print(stats)

    _ = build_ppo_batch(episodes=episodes)
    _ = build_grpo_batch(episodes=episodes)
    return 0


def _cmd_test(_args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    tests_dir = repo_root / "tests"
    report_path = getattr(_args, "report", None)
    capture_output = bool(getattr(_args, "capture_output", False))
    if capture_output and not report_path:
        raise SystemExit("--capture-output requires --report")
    report = run_unittest(
        tests_dir=tests_dir,
        report_path=report_path,
        verbosity=2,
        capture_output=capture_output,
    )
    return 0 if report.ok else 1


def _cmd_data(args: argparse.Namespace) -> int:
    argv = list(args.argv)
    if argv and argv[0] == "--":
        argv = argv[1:]
    return int(data_main(argv))


def _cmd_train(args: argparse.Namespace) -> int:
    run = None
    if not args.no_log:
        run = create_run(
            runs_root=args.runs_root,
            name=args.run_name,
            prefix=f"train_{args.algo}",
            meta={"cmd": "train", "algo": args.algo},
        )
        run.write_json(
            "config.json",
            {
                "algo": args.algo,
                "probe_cost": float(args.probe_cost),
                "seed": int(args.seed),
                "iterations": int(args.iterations),
                "episodes_per_iter": int(args.episodes_per_iter),
                "max_steps": int(args.max_steps),
                "gamma": float(args.gamma),
                "lam": float(args.lam),
                "clip_eps": float(args.clip_eps),
                "policy_lr": float(args.policy_lr),
                "value_lr": float(args.value_lr),
                "beta_internal": float(args.beta_internal),
                "checkpoint_every": int(args.checkpoint_every),
                "eval_episodes": int(args.eval_episodes),
                "post_tests": bool(not args.no_post_tests),
            },
        )

    if args.algo == "ppo":
        cfg = PPOTrainConfig(
            seed=int(args.seed),
            iterations=int(args.iterations),
            episodes_per_iter=int(args.episodes_per_iter),
            max_steps=int(args.max_steps),
            gamma=float(args.gamma),
            lam=float(args.lam),
            clip_eps=float(args.clip_eps),
            policy_lr=float(args.policy_lr),
            value_lr=float(args.value_lr),
            beta_internal=float(args.beta_internal),
        )
        policy, value_fn, history = train_ppo_hidden_bit(probe_cost=float(args.probe_cost), config=cfg)
    elif args.algo == "grpo":
        cfg = GRPOTrainConfig(
            seed=int(args.seed),
            iterations=int(args.iterations),
            episodes_per_iter=int(args.episodes_per_iter),
            max_steps=int(args.max_steps),
            gamma=float(args.gamma),
            lam=float(args.lam),
            clip_eps=float(args.clip_eps),
            policy_lr=float(args.policy_lr),
            value_lr=float(args.value_lr),
            beta_internal=float(args.beta_internal),
        )
        policy, value_fn, history = train_grpo_hidden_bit(probe_cost=float(args.probe_cost), config=cfg)
    else:
        raise ValueError(f"Unknown train algo: {args.algo}")

    if not history:
        print("No training steps ran.")
        return 0

    first = history[0]
    last = history[-1]
    print(f"train[{args.algo}] start: {first}")
    print(f"train[{args.algo}] end:   {last}")

    if run is not None:
        # Persist training curve.
        for m in history:
            run.append_jsonl(
                "train_metrics.jsonl",
                {
                    "iteration": int(m.iteration),
                    "avg_return": float(m.avg_return),
                    "avg_success": float(m.avg_success),
                    "avg_probes": float(m.avg_probes),
                },
            )

        # Checkpoints (tabular; cheap).
        ckpt_every = max(1, int(args.checkpoint_every))
        for m in history:
            if (int(m.iteration) % ckpt_every) != 0 and int(m.iteration) != int(history[-1].iteration):
                continue
            save_checkpoint(
                path=run.path("checkpoints", f"iter_{int(m.iteration):04d}.json"),
                policy=policy,
                value_fn=value_fn,
                metadata={"iteration": int(m.iteration)},
            )
        save_checkpoint(
            path=run.path("checkpoints", "final.json"),
            policy=policy,
            value_fn=value_fn,
            metadata={"iteration": int(history[-1].iteration)},
        )

        # Post-train eval on a held-out seed.
        eval_seed = int(args.seed) + 999
        eval_metrics = evaluate_hidden_bit_policy(
            policy=policy,
            probe_cost=float(args.probe_cost),
            seed=eval_seed,
            episodes=int(args.eval_episodes),
            max_steps=int(args.max_steps),
            beta_internal=float(args.beta_internal),
            cost_key="probe_cost",
            cost_sign=-1.0,
        )
        run.write_json("eval.json", {"seed": eval_seed, **eval_metrics})

        # Optional: record unit test report under the run dir (no downloads).
        if not args.no_post_tests:
            repo_root = Path(__file__).resolve().parents[1]
            tests_dir = repo_root / "tests"
            _ = run_unittest(
                tests_dir=tests_dir,
                report_path=run.path("tests.json"),
                verbosity=1,
                capture_output=True,
            )

        run.write_json(
            "train_summary.json",
            {
                "start": {
                    "iteration": int(first.iteration),
                    "avg_return": float(first.avg_return),
                    "avg_success": float(first.avg_success),
                    "avg_probes": float(first.avg_probes),
                },
                "end": {
                    "iteration": int(last.iteration),
                    "avg_return": float(last.avg_return),
                    "avg_success": float(last.avg_success),
                    "avg_probes": float(last.avg_probes),
                },
            },
        )

        print(f"[OK] logs written to: {run.dir}")
    return 0


def _build_llm_from_args(args: argparse.Namespace):
    if args.llm == "mock":
        def respond(prompt: str) -> str:
            if "Task: WebArena" in prompt or "Task: WorkArena" in prompt:
                return '{"kind":"task","action_type":"finish","task_detail":""}'
            return "SELECT 1"

        return MockLLM(respond=respond, name="mock")
    if args.llm == "openai":
        model = getattr(args, "openai_model", None) or "gpt-4o-mini"
        base_url = getattr(args, "openai_base_url", None) or "https://api.openai.com/v1"
        timeout_s = int(getattr(args, "openai_timeout_s", 120))
        return OpenAIChatLLM(model=model, base_url=base_url, timeout_s=timeout_s)
    raise SystemExit(f"Unsupported --llm {args.llm!r} (supported: mock, openai)")


def _cmd_text2sql_eval(args: argparse.Namespace) -> int:
    llm = _build_llm_from_args(args)
    db_root = Path(args.db_root).expanduser().resolve() if args.db_root else None
    config = Text2SQLEvalConfig(
        data_path=Path(args.data_path).expanduser().resolve(),
        db_root=db_root,
        eval_mode=args.eval_mode,
        max_steps=int(args.max_steps),
        cost_per_1k_tokens=float(args.cost_per_1k_tokens),
    )

    model = None
    if args.agent == "voi":
        if not args.success_model:
            raise SystemExit("--success-model is required for --agent voi")
        model = LogisticRegression.load(Path(args.success_model).expanduser().resolve())

    run = create_run(
        runs_root=args.runs_root,
        name=args.run_name,
        prefix="text2sql_eval",
        meta={"task": "text2sql", "agent": args.agent},
    )
    run.write_json(
        "config.json",
        {
            "agent": args.agent,
            "data_path": str(config.data_path),
            "db_root": str(config.db_root) if config.db_root is not None else None,
            "eval_mode": config.eval_mode,
            "max_steps": int(config.max_steps),
            "cost_per_1k_tokens": float(config.cost_per_1k_tokens),
            "llm": args.llm,
            "success_model": args.success_model,
        },
    )

    metrics, records = evaluate_text2sql(llm=llm, agent_kind=args.agent, config=config, success_model=model)
    run.write_json("metrics.json", metrics)
    for r in records:
        run.append_jsonl("episodes.jsonl", r)
    print(f"[OK] metrics written to: {run.path('metrics.json')}")
    print(f"[OK] episodes written to: {run.path('episodes.jsonl')}")
    print(f"[OK] run dir: {run.dir}")
    return 0


def _cmd_text2sql_train_voi(args: argparse.Namespace) -> int:
    llm = _build_llm_from_args(args)
    db_root = Path(args.db_root).expanduser().resolve() if args.db_root else None
    train_cfg = Text2SQLTrainVOIConfig(
        data_path=Path(args.train_path).expanduser().resolve(),
        db_root=db_root,
        eval_mode=args.eval_mode,
        max_steps=int(args.max_steps),
        cost_per_1k_tokens=float(args.cost_per_1k_tokens),
        epochs=int(args.epochs),
        lr=float(args.lr),
        l2=float(args.l2),
    )

    eval_path = Path(args.eval_path).expanduser().resolve() if args.eval_path else train_cfg.data_path
    eval_cfg = Text2SQLEvalConfig(
        data_path=eval_path,
        db_root=db_root,
        eval_mode=args.eval_mode,
        max_steps=int(args.max_steps),
        cost_per_1k_tokens=float(args.cost_per_1k_tokens),
    )

    run = create_run(
        runs_root=args.runs_root,
        name=args.run_name,
        prefix="text2sql_train_voi",
        meta={"task": "text2sql", "train": "voi"},
    )
    run.write_json(
        "train_config.json",
        {
            "train_path": str(train_cfg.data_path),
            "eval_path": str(eval_cfg.data_path),
            "db_root": str(train_cfg.db_root) if train_cfg.db_root is not None else None,
            "eval_mode": train_cfg.eval_mode,
            "max_steps": int(train_cfg.max_steps),
            "cost_per_1k_tokens": float(train_cfg.cost_per_1k_tokens),
            "epochs": int(train_cfg.epochs),
            "lr": float(train_cfg.lr),
            "l2": float(train_cfg.l2),
            "llm": args.llm,
        },
    )

    model, report = train_voi_text2sql(llm=llm, config=train_cfg)
    model_path = model.save(run.path("success_model.json"))
    run.write_json("train_report.json", report)

    run.write_json("baselines.json", {"agents": ["direct", "schema_first", "voi"]})
    for agent_kind in ("direct", "schema_first", "voi"):
        metrics, records = evaluate_text2sql(
            llm=llm, agent_kind=agent_kind, config=eval_cfg, success_model=model if agent_kind == "voi" else None
        )
        run.write_json(f"metrics_{agent_kind}.json", metrics)
        for r in records:
            run.append_jsonl(f"episodes_{agent_kind}.jsonl", r)

    print(f"[OK] success model: {model_path}")
    print(f"[OK] run dir: {run.dir}")
    return 0


def _build_driver_from_args(args: argparse.Namespace, *, default_mock_driver):
    spec = str(getattr(args, "driver", "mock"))
    kwargs_text = getattr(args, "driver_kwargs", None)
    kwargs = None
    if kwargs_text:
        try:
            parsed = json.loads(str(kwargs_text))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid --driver-kwargs JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise SystemExit("--driver-kwargs must be a JSON object")
        kwargs = {str(k): v for k, v in parsed.items()}
    if spec == "mock":
        return default_mock_driver()
    if spec.startswith("python:"):
        return load_python_driver(spec, kwargs=kwargs)
    if spec.startswith("subprocess:"):
        cmd = shlex.split(spec[len("subprocess:") :].strip())
        if not cmd:
            raise SystemExit("Invalid --driver subprocess:... (empty command)")
        cwd = getattr(args, "driver_cwd", None)
        timeout_s = float(getattr(args, "driver_timeout_s", 120))
        return SubprocessJSONLDriver(command=cmd, cwd=cwd, timeout_s=timeout_s)
    # Treat as python module spec for convenience.
    return load_python_driver(spec, kwargs=kwargs)


def _cmd_webarena_eval(args: argparse.Namespace) -> int:
    llm = _build_llm_from_args(args)
    config = WebArenaEvalConfig(
        data_path=Path(args.data_path).expanduser().resolve(),
        max_steps=int(args.max_steps),
        cost_per_1k_tokens=float(args.cost_per_1k_tokens),
    )
    driver = _build_driver_from_args(args, default_mock_driver=MockWebArenaDriver)

    model = None
    if args.agent == "voi":
        if not args.success_model:
            raise SystemExit("--success-model is required for --agent voi")
        model = LogisticRegression.load(Path(args.success_model).expanduser().resolve())

    run = create_run(
        runs_root=args.runs_root,
        name=args.run_name,
        prefix="webarena_eval",
        meta={"task": "webarena", "agent": args.agent, "driver": getattr(driver, "name", "driver")},
    )
    run.write_json(
        "config.json",
        {
            "agent": args.agent,
            "data_path": str(config.data_path),
            "max_steps": int(config.max_steps),
            "cost_per_1k_tokens": float(config.cost_per_1k_tokens),
            "llm": args.llm,
            "success_model": args.success_model,
            "driver": str(args.driver),
        },
    )
    try:
        metrics, records = evaluate_webarena(llm=llm, agent_kind=args.agent, config=config, driver=driver, success_model=model)
    finally:
        try:
            driver.close()
        except Exception:
            pass
    run.write_json("metrics.json", metrics)
    for r in records:
        run.append_jsonl("episodes.jsonl", r)
    print(f"[OK] metrics written to: {run.path('metrics.json')}")
    print(f"[OK] episodes written to: {run.path('episodes.jsonl')}")
    print(f"[OK] run dir: {run.dir}")
    return 0


def _cmd_webarena_train_voi(args: argparse.Namespace) -> int:
    llm = _build_llm_from_args(args)
    train_cfg = WebArenaTrainVOIConfig(
        data_path=Path(args.train_path).expanduser().resolve(),
        max_steps=int(args.max_steps),
        cost_per_1k_tokens=float(args.cost_per_1k_tokens),
        epochs=int(args.epochs),
        lr=float(args.lr),
        l2=float(args.l2),
    )
    eval_path = Path(args.eval_path).expanduser().resolve() if args.eval_path else train_cfg.data_path
    eval_cfg = WebArenaEvalConfig(
        data_path=eval_path,
        max_steps=int(args.max_steps),
        cost_per_1k_tokens=float(args.cost_per_1k_tokens),
    )
    driver = _build_driver_from_args(args, default_mock_driver=MockWebArenaDriver)

    run = create_run(
        runs_root=args.runs_root,
        name=args.run_name,
        prefix="webarena_train_voi",
        meta={"task": "webarena", "train": "voi", "driver": getattr(driver, "name", "driver")},
    )
    run.write_json(
        "train_config.json",
        {
            "train_path": str(train_cfg.data_path),
            "eval_path": str(eval_cfg.data_path),
            "max_steps": int(train_cfg.max_steps),
            "cost_per_1k_tokens": float(train_cfg.cost_per_1k_tokens),
            "epochs": int(train_cfg.epochs),
            "lr": float(train_cfg.lr),
            "l2": float(train_cfg.l2),
            "llm": args.llm,
            "driver": str(args.driver),
        },
    )

    try:
        model, report = train_voi_webarena(llm=llm, config=train_cfg, driver=driver)
        model_path = model.save(run.path("success_model.json"))
        run.write_json("train_report.json", report)

        run.write_json("baselines.json", {"agents": ["direct", "probe_first", "voi"]})
        for agent_kind in ("direct", "probe_first", "voi"):
            metrics, records = evaluate_webarena(
                llm=llm,
                agent_kind=agent_kind,
                config=eval_cfg,
                driver=driver,
                success_model=model if agent_kind == "voi" else None,
            )
            run.write_json(f"metrics_{agent_kind}.json", metrics)
            for r in records:
                run.append_jsonl(f"episodes_{agent_kind}.jsonl", r)
    finally:
        try:
            driver.close()
        except Exception:
            pass

    print(f"[OK] success model: {model_path}")
    print(f"[OK] run dir: {run.dir}")
    return 0


def _cmd_workarena_eval(args: argparse.Namespace) -> int:
    llm = _build_llm_from_args(args)
    config = WorkArenaEvalConfig(
        data_path=Path(args.data_path).expanduser().resolve(),
        max_steps=int(args.max_steps),
        cost_per_1k_tokens=float(args.cost_per_1k_tokens),
    )
    driver = _build_driver_from_args(args, default_mock_driver=MockWorkArenaDriver)

    model = None
    if args.agent == "voi":
        if not args.success_model:
            raise SystemExit("--success-model is required for --agent voi")
        model = LogisticRegression.load(Path(args.success_model).expanduser().resolve())

    run = create_run(
        runs_root=args.runs_root,
        name=args.run_name,
        prefix="workarena_eval",
        meta={"task": "workarena", "agent": args.agent, "driver": getattr(driver, "name", "driver")},
    )
    run.write_json(
        "config.json",
        {
            "agent": args.agent,
            "data_path": str(config.data_path),
            "max_steps": int(config.max_steps),
            "cost_per_1k_tokens": float(config.cost_per_1k_tokens),
            "llm": args.llm,
            "success_model": args.success_model,
            "driver": str(args.driver),
        },
    )
    try:
        metrics, records = evaluate_workarena(
            llm=llm, agent_kind=args.agent, config=config, driver=driver, success_model=model
        )
    finally:
        try:
            driver.close()
        except Exception:
            pass
    run.write_json("metrics.json", metrics)
    for r in records:
        run.append_jsonl("episodes.jsonl", r)
    print(f"[OK] metrics written to: {run.path('metrics.json')}")
    print(f"[OK] episodes written to: {run.path('episodes.jsonl')}")
    print(f"[OK] run dir: {run.dir}")
    return 0


def _cmd_workarena_train_voi(args: argparse.Namespace) -> int:
    llm = _build_llm_from_args(args)
    train_cfg = WorkArenaTrainVOIConfig(
        data_path=Path(args.train_path).expanduser().resolve(),
        max_steps=int(args.max_steps),
        cost_per_1k_tokens=float(args.cost_per_1k_tokens),
        epochs=int(args.epochs),
        lr=float(args.lr),
        l2=float(args.l2),
    )
    eval_path = Path(args.eval_path).expanduser().resolve() if args.eval_path else train_cfg.data_path
    eval_cfg = WorkArenaEvalConfig(
        data_path=eval_path,
        max_steps=int(args.max_steps),
        cost_per_1k_tokens=float(args.cost_per_1k_tokens),
    )
    driver = _build_driver_from_args(args, default_mock_driver=MockWorkArenaDriver)

    run = create_run(
        runs_root=args.runs_root,
        name=args.run_name,
        prefix="workarena_train_voi",
        meta={"task": "workarena", "train": "voi", "driver": getattr(driver, "name", "driver")},
    )
    run.write_json(
        "train_config.json",
        {
            "train_path": str(train_cfg.data_path),
            "eval_path": str(eval_cfg.data_path),
            "max_steps": int(train_cfg.max_steps),
            "cost_per_1k_tokens": float(train_cfg.cost_per_1k_tokens),
            "epochs": int(train_cfg.epochs),
            "lr": float(train_cfg.lr),
            "l2": float(train_cfg.l2),
            "llm": args.llm,
            "driver": str(args.driver),
        },
    )

    try:
        model, report = train_voi_workarena(llm=llm, config=train_cfg, driver=driver)
        model_path = model.save(run.path("success_model.json"))
        run.write_json("train_report.json", report)

        run.write_json("baselines.json", {"agents": ["direct", "probe_first", "voi"]})
        for agent_kind in ("direct", "probe_first", "voi"):
            metrics, records = evaluate_workarena(
                llm=llm,
                agent_kind=agent_kind,
                config=eval_cfg,
                driver=driver,
                success_model=model if agent_kind == "voi" else None,
            )
            run.write_json(f"metrics_{agent_kind}.json", metrics)
            for r in records:
                run.append_jsonl(f"episodes_{agent_kind}.jsonl", r)
    finally:
        try:
            driver.close()
        except Exception:
            pass

    print(f"[OK] success model: {model_path}")
    print(f"[OK] run dir: {run.dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="propo_voi")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rollout = sub.add_parser("rollout", help="Run a toy rollout and batch builders.")
    p_rollout.add_argument("--algo", choices=["propo_voi", "propo", "react"], default="propo_voi")
    p_rollout.add_argument("--episodes", type=int, default=3)
    p_rollout.add_argument("--max-steps", type=int, default=8)
    p_rollout.add_argument("--probe-cost", type=float, default=0.1)
    p_rollout.add_argument("--seed", type=int, default=0)
    p_rollout.add_argument("--threshold", type=float, default=0.0)
    p_rollout.set_defaults(func=_cmd_rollout)

    p_test = sub.add_parser("test", help="Run logic-level unit tests (no downloads).")
    p_test.add_argument("--report", default=None, help="Write a machine-readable JSON report to this path.")
    p_test.add_argument(
        "--capture-output",
        action="store_true",
        help="Capture stdout/stderr and write tests_*.txt next to --report.",
    )
    p_test.set_defaults(func=_cmd_test)

    p_data = sub.add_parser("data", help="Data verify/process/download (download is explicit).")
    p_data.add_argument("argv", nargs=argparse.REMAINDER, help="Arguments passed to propo_voi.data pipeline.")
    p_data.set_defaults(func=_cmd_data)

    p_train = sub.add_parser("train", help="Train tabular PPO/GRPO on the toy HiddenBitEnv.")
    p_train.add_argument("--algo", choices=["ppo", "grpo"], default="ppo")
    p_train.add_argument("--probe-cost", type=float, default=0.1)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--iterations", type=int, default=60)
    p_train.add_argument("--episodes-per-iter", type=int, default=128)
    p_train.add_argument("--max-steps", type=int, default=2)
    p_train.add_argument("--gamma", type=float, default=0.99)
    p_train.add_argument("--lam", type=float, default=0.95)
    p_train.add_argument("--clip-eps", type=float, default=0.2)
    p_train.add_argument("--policy-lr", type=float, default=2.0)
    p_train.add_argument("--value-lr", type=float, default=1.0)
    p_train.add_argument("--beta-internal", type=float, default=0.0)
    p_train.add_argument("--runs-root", default="runs", help="Root directory for run logs.")
    p_train.add_argument("--run-name", default=None, help="Optional run directory name under runs-root.")
    p_train.add_argument("--no-log", action="store_true", help="Disable writing run logs/checkpoints.")
    p_train.add_argument("--checkpoint-every", type=int, default=10)
    p_train.add_argument("--eval-episodes", type=int, default=512)
    p_train.add_argument("--no-post-tests", action="store_true", help="Skip recording unit test report after training.")
    p_train.set_defaults(func=_cmd_train)

    p_t2s = sub.add_parser("text2sql", help="Run Text-to-SQL eval/train (requires local dataset; no downloads).")
    t2s_sub = p_t2s.add_subparsers(dest="text2sql_cmd", required=True)

    p_t2s_eval = t2s_sub.add_parser("eval", help="Evaluate an agent on a local Text-to-SQL dataset.")
    p_t2s_eval.add_argument("--data-path", required=True)
    p_t2s_eval.add_argument("--db-root", default=None, help="Root directory containing sqlite DBs (optional).")
    p_t2s_eval.add_argument("--eval-mode", choices=["exact", "exec"], default="exact")
    p_t2s_eval.add_argument("--agent", choices=["direct", "schema_first", "voi"], default="direct")
    p_t2s_eval.add_argument("--success-model", default=None, help="Path to a trained success model JSON (for voi).")
    p_t2s_eval.add_argument("--max-steps", type=int, default=3)
    p_t2s_eval.add_argument("--cost-per-1k-tokens", type=float, default=1.0)
    p_t2s_eval.add_argument("--llm", choices=["mock", "openai"], default="mock")
    p_t2s_eval.add_argument("--openai-model", default="gpt-4o-mini")
    p_t2s_eval.add_argument("--openai-base-url", default="https://api.openai.com/v1")
    p_t2s_eval.add_argument("--openai-timeout-s", type=int, default=120)
    p_t2s_eval.add_argument("--runs-root", default="runs")
    p_t2s_eval.add_argument("--run-name", default=None)
    p_t2s_eval.set_defaults(func=_cmd_text2sql_eval)

    p_t2s_train = t2s_sub.add_parser("train-voi", help="Train success(belief) model for VOI gating and evaluate.")
    p_t2s_train.add_argument("--train-path", required=True)
    p_t2s_train.add_argument("--eval-path", default=None)
    p_t2s_train.add_argument("--db-root", default=None)
    p_t2s_train.add_argument("--eval-mode", choices=["exact", "exec"], default="exact")
    p_t2s_train.add_argument("--max-steps", type=int, default=3)
    p_t2s_train.add_argument("--cost-per-1k-tokens", type=float, default=1.0)
    p_t2s_train.add_argument("--epochs", type=int, default=100)
    p_t2s_train.add_argument("--lr", type=float, default=0.5)
    p_t2s_train.add_argument("--l2", type=float, default=0.0)
    p_t2s_train.add_argument("--llm", choices=["mock", "openai"], default="mock")
    p_t2s_train.add_argument("--openai-model", default="gpt-4o-mini")
    p_t2s_train.add_argument("--openai-base-url", default="https://api.openai.com/v1")
    p_t2s_train.add_argument("--openai-timeout-s", type=int, default=120)
    p_t2s_train.add_argument("--runs-root", default="runs")
    p_t2s_train.add_argument("--run-name", default=None)
    p_t2s_train.set_defaults(func=_cmd_text2sql_train_voi)

    p_wa = sub.add_parser("webarena", help="Run WebArena eval/train (requires external simulator; mock driver exists).")
    wa_sub = p_wa.add_subparsers(dest="webarena_cmd", required=True)

    p_wa_eval = wa_sub.add_parser("eval", help="Evaluate an agent on a local WebArena task file.")
    p_wa_eval.add_argument("--data-path", required=True)
    p_wa_eval.add_argument("--agent", choices=["direct", "probe_first", "voi"], default="direct")
    p_wa_eval.add_argument("--success-model", default=None, help="Path to a trained success model JSON (for voi).")
    p_wa_eval.add_argument("--max-steps", type=int, default=16)
    p_wa_eval.add_argument("--cost-per-1k-tokens", type=float, default=1.0)
    p_wa_eval.add_argument("--llm", choices=["mock", "openai"], default="mock")
    p_wa_eval.add_argument("--openai-model", default="gpt-4o-mini")
    p_wa_eval.add_argument("--openai-base-url", default="https://api.openai.com/v1")
    p_wa_eval.add_argument("--openai-timeout-s", type=int, default=120)
    p_wa_eval.add_argument("--driver", default="mock", help="mock | python:<module>[:factory] | subprocess:<cmd...>")
    p_wa_eval.add_argument("--driver-kwargs", default=None, help="JSON object passed to python driver factory.")
    p_wa_eval.add_argument("--driver-cwd", default=None)
    p_wa_eval.add_argument("--driver-timeout-s", type=float, default=120)
    p_wa_eval.add_argument("--runs-root", default="runs")
    p_wa_eval.add_argument("--run-name", default=None)
    p_wa_eval.set_defaults(func=_cmd_webarena_eval)

    p_wa_train = wa_sub.add_parser("train-voi", help="Train a success(belief) model for VOI gating and evaluate.")
    p_wa_train.add_argument("--train-path", required=True)
    p_wa_train.add_argument("--eval-path", default=None)
    p_wa_train.add_argument("--max-steps", type=int, default=16)
    p_wa_train.add_argument("--cost-per-1k-tokens", type=float, default=1.0)
    p_wa_train.add_argument("--epochs", type=int, default=100)
    p_wa_train.add_argument("--lr", type=float, default=0.5)
    p_wa_train.add_argument("--l2", type=float, default=0.0)
    p_wa_train.add_argument("--llm", choices=["mock", "openai"], default="mock")
    p_wa_train.add_argument("--openai-model", default="gpt-4o-mini")
    p_wa_train.add_argument("--openai-base-url", default="https://api.openai.com/v1")
    p_wa_train.add_argument("--openai-timeout-s", type=int, default=120)
    p_wa_train.add_argument("--driver", default="mock", help="mock | python:<module>[:factory] | subprocess:<cmd...>")
    p_wa_train.add_argument("--driver-kwargs", default=None, help="JSON object passed to python driver factory.")
    p_wa_train.add_argument("--driver-cwd", default=None)
    p_wa_train.add_argument("--driver-timeout-s", type=float, default=120)
    p_wa_train.add_argument("--runs-root", default="runs")
    p_wa_train.add_argument("--run-name", default=None)
    p_wa_train.set_defaults(func=_cmd_webarena_train_voi)

    p_wk = sub.add_parser("workarena", help="Run WorkArena eval/train (requires external simulator; mock driver exists).")
    wk_sub = p_wk.add_subparsers(dest="workarena_cmd", required=True)

    p_wk_eval = wk_sub.add_parser("eval", help="Evaluate an agent on a local WorkArena task file.")
    p_wk_eval.add_argument("--data-path", required=True)
    p_wk_eval.add_argument("--agent", choices=["direct", "probe_first", "voi"], default="direct")
    p_wk_eval.add_argument("--success-model", default=None, help="Path to a trained success model JSON (for voi).")
    p_wk_eval.add_argument("--max-steps", type=int, default=16)
    p_wk_eval.add_argument("--cost-per-1k-tokens", type=float, default=1.0)
    p_wk_eval.add_argument("--llm", choices=["mock", "openai"], default="mock")
    p_wk_eval.add_argument("--openai-model", default="gpt-4o-mini")
    p_wk_eval.add_argument("--openai-base-url", default="https://api.openai.com/v1")
    p_wk_eval.add_argument("--openai-timeout-s", type=int, default=120)
    p_wk_eval.add_argument("--driver", default="mock", help="mock | python:<module>[:factory] | subprocess:<cmd...>")
    p_wk_eval.add_argument("--driver-kwargs", default=None, help="JSON object passed to python driver factory.")
    p_wk_eval.add_argument("--driver-cwd", default=None)
    p_wk_eval.add_argument("--driver-timeout-s", type=float, default=120)
    p_wk_eval.add_argument("--runs-root", default="runs")
    p_wk_eval.add_argument("--run-name", default=None)
    p_wk_eval.set_defaults(func=_cmd_workarena_eval)

    p_wk_train = wk_sub.add_parser("train-voi", help="Train a success(belief) model for VOI gating and evaluate.")
    p_wk_train.add_argument("--train-path", required=True)
    p_wk_train.add_argument("--eval-path", default=None)
    p_wk_train.add_argument("--max-steps", type=int, default=16)
    p_wk_train.add_argument("--cost-per-1k-tokens", type=float, default=1.0)
    p_wk_train.add_argument("--epochs", type=int, default=100)
    p_wk_train.add_argument("--lr", type=float, default=0.5)
    p_wk_train.add_argument("--l2", type=float, default=0.0)
    p_wk_train.add_argument("--llm", choices=["mock", "openai"], default="mock")
    p_wk_train.add_argument("--openai-model", default="gpt-4o-mini")
    p_wk_train.add_argument("--openai-base-url", default="https://api.openai.com/v1")
    p_wk_train.add_argument("--openai-timeout-s", type=int, default=120)
    p_wk_train.add_argument("--driver", default="mock", help="mock | python:<module>[:factory] | subprocess:<cmd...>")
    p_wk_train.add_argument("--driver-kwargs", default=None, help="JSON object passed to python driver factory.")
    p_wk_train.add_argument("--driver-cwd", default=None)
    p_wk_train.add_argument("--driver-timeout-s", type=float, default=120)
    p_wk_train.add_argument("--runs-root", default="runs")
    p_wk_train.add_argument("--run-name", default=None)
    p_wk_train.set_defaults(func=_cmd_workarena_train_voi)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
