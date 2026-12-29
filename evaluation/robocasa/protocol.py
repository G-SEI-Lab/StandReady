"""Seed-2 RoboCasa task plan and success-rate accounting (standard library only)."""

import json
from pathlib import Path

ARMS = ("Panda", "Kinova3", "UR5e")
TASKS = (
    "CloseDrawer",
    "CloseMicrowave",
    "TurnOnSinkFaucet",
    "CloseBlenderLid",
    "CloseDishwasher",
    "CoffeeSetupMug",
    "OpenCabinet",
    "OpenFridge",
    "OpenOven",
    "PickPlaceCounterToCabinet",
    "PickPlaceCounterToDrawer",
    "PickPlaceCounterToMicrowave",
    "PickPlaceCounterToSink",
    "PickPlaceStoveToCounter",
    "SlideDishwasherRack",
)
# Historical layout/style IDs in the split directory map to RoboCasa 1.0 pairs.
LAYOUTS = {1: (2, 2), 4: (5, 5), 7: (8, 4), 8: (9, 8), 9: (10, 7)}
HORIZON = 1500


def cases(tasks=TASKS, arms=ARMS, limit=None):
    count = 0
    for task in tasks:
        for old, (layout, style) in LAYOUTS.items():
            if task == "OpenOven" and old not in (1, 8):
                continue
            if task == "PickPlaceCounterToMicrowave" and old == 8:
                continue
            for ep in range(10):
                for arm in arms:
                    if limit is not None and count >= limit:
                        return
                    yield dict(
                        task=task,
                        arm=arm,
                        old_layout=old,
                        old_style=old,
                        layout=layout,
                        style=style,
                        episode=ep,
                        episode_seed=20000 + ep,
                        seed=2,
                    )
                    count += 1


def relative(row):
    return (
        Path(row["task"])
        / f"oldL{row['old_layout']}_S{row['old_style']}"
        / f"seed2_ep{row['episode']}"
    )


def result_path(root, row):
    return root / "results" / relative(row) / row["arm"] / "result.json"


def summarize(root, plan):
    groups = {}
    for row in plan:
        path = result_path(root, row)
        if not path.is_file():
            status = "missing"
            passed = False
        else:
            record = json.loads(path.read_text())
            if any(record.get(k) != v for k, v in row.items()):
                raise ValueError(f"Case identity mismatch in {path}")
            status = record["status"]
            if (
                status not in ("completed", "policy_failed", "error")
                or type(record["success"]) is not bool
            ):
                raise ValueError(f"Invalid rollout in {path}")
            passed = status == "completed" and record["success"]
        for name in ("overall", row["arm"], row["task"], row["task"] + "/" + row["arm"]):
            stats = groups.setdefault(
                name, dict(planned=0, success=0, completed=0, policy_failed=0, error=0, missing=0)
            )
            stats["planned"] += 1
            stats[status] += 1
            stats["success"] += int(passed)
    for stats in groups.values():
        stats["success_rate"] = stats["success"] / stats["planned"]
    return groups
