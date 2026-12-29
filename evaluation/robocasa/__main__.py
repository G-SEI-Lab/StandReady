"""Run from the repository root with python -m evaluation.robocasa."""

import argparse
import json
import os
from pathlib import Path

from .protocol import ARMS, HORIZON, TASKS, cases, relative, result_path, summarize


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "predict", "score"])
    parser.add_argument("--output", type=Path, default=Path("outputs/robocasa"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--limit", type=int, help="Maximum number of task/scene/arm cases")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path, default=Path("conf/standready.yaml"))
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--scenes", type=Path, help="Root of the frozen RoboCasa episodes")
    parser.add_argument("--policy", help="WebSocket URL of the RoboCasa OpenPI server")
    args = parser.parse_args()
    if args.command != "score" and not args.checkpoint:
        parser.error("predict and run require --checkpoint")
    if args.command == "run" and not args.policy:
        parser.error("run requires --policy")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


def evaluate(args, row, predictor):
    from . import scene, views
    from .policy import connect_policy, rollout

    folder = args.scenes / relative(row) if args.scenes else None
    record = dict(row, success=False, scene_source="frozen" if folder else "seeded")
    with scene.episode(row, row["arm"], folder, HORIZON) as (env, yaw):
        obs = views.observe(env, row, frozen=folder is not None)
        if obs is None:
            return dict(record, status="policy_failed", reason="No valid observation")
        xy, score = predictor.predict(obs, row["arm"], row["task"], env._ep_lang_str)
        target = [*xy, yaw]
        scene.place(env, target)
        record.update(target_se2=target, score=score)
        if args.command == "predict":
            return dict(record, status="predicted")
        with connect_policy(args.policy) as infer:
            passed, steps = rollout(env, infer, HORIZON)
        return dict(record, status="completed", success=passed, steps=steps)


def main():
    args = cli()
    plan = list(
        cases([args.task] if args.task else TASKS, [args.arm] if args.arm else ARMS, args.limit)
    )
    if args.command == "score":
        print(json.dumps(summarize(args.output, plan), indent=2))
        return
    os.environ.setdefault("MUJOCO_GL", "egl")
    from .predict import Predictor

    predictor = Predictor(args.checkpoint, args.config, args.geometry)
    errors = 0
    for row in plan:
        path = result_path(args.output, row)
        if args.command == "predict":
            path = path.with_name("prediction.json")
        if path.exists():
            raise FileExistsError(f"{path} already exists. Choose a fresh --output directory.")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            record = evaluate(args, row, predictor)
        except Exception as exc:
            record = dict(row, status="error", success=False, error=str(exc))
            errors += 1
            if len(plan) == 1:
                path.write_text(json.dumps(record, indent=2) + "\n")
                raise
        path.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
    if args.command == "run":
        print(json.dumps(summarize(args.output, plan)["overall"], indent=2))
    if errors:
        raise SystemExit(f"{errors} evaluation errors. See individual result files.")


if __name__ == "__main__":
    main()
