# StandReady on RoboCasa

Run the commands below from the repository root. This evaluator covers the 15-task RoboCasa 1.0 experiment with Panda, Kinova3 and UR5e on an Omron base. It uses an external RoboCasa π0.5 policy for manipulation.

## Install

Create a separate Linux environment with Python 3.11, Git, NVIDIA drivers, EGL and a BF16-capable GPU. The simulator pins NumPy 2.2.5 and uses a different PyTorch and Transformers stack from training. The [evaluation requirements](requirements.txt) install editable RoboCasa and robosuite checkouts. The pinned robosuite revision includes the mobile base velocity controller used by this experiment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r evaluation/robocasa/requirements.txt
python -m robocasa.scripts.setup_macros
python -m robocasa.scripts.download_kitchen_assets --type all
export MUJOCO_GL=egl
```

Keep the kitchen assets writable. RoboCasa creates temporary XML files while loading objects. The client speaks the [OpenPI WebSocket protocol](https://github.com/Physical-Intelligence/openpi) using MessagePack. The server and its weights are separate.

## Check one prediction

Download and verify the [main experiment checkpoint](../../README.md#pretrained-weights) and prepare the [InstructBLIP backbone and processor](../../README.md#instructblip). The released checkpoint includes robot geometry for all three arms. To use your own [training checkpoint](../../README.md#outputs-and-resume), set `CKPT` to its path and provide `data/dataset/robot_geometry.json` or pass `--geometry PATH`. The evaluator reads the architecture and asset paths from [the training config](../../conf/standready.yaml) unless you specify `--config PATH`.

```bash
CKPT=assets/standready.pt
python -m evaluation.robocasa predict --checkpoint "$CKPT" \
  --task CloseDrawer --arm Panda --limit 1 --output outputs/check
```

This renders the scene, selects a view, predicts the standing position and moves the base without stepping physics. It writes `prediction.json` without contacting a policy server. Check for `status: predicted` and the world-frame `target_se2` in metres and radians.

## Run manipulation

Start a compatible RoboCasa π0.5 server separately. Replace the example URL with your endpoint. The policy receives the native task prompt, three 224 × 224 RGB images and a 16-value state. Each response must contain at least five actions with 7 or 12 values per step. The evaluator executes five actions per query, holds the base and torso fixed and stops on success or at 1,500 steps.

```bash
POLICY=ws://127.0.0.1:8000
python -m evaluation.robocasa run --checkpoint "$CKPT" --policy "$POLICY" \
  --task CloseDrawer --arm Panda --limit 1 --output outputs/one
python -m evaluation.robocasa score --task CloseDrawer --arm Panda --limit 1 --output outputs/one
```

By default, the simulator generates a seeded kitchen and searches the configured viewpoints. For the **paper protocol**, supply the frozen episode archive with `--scenes`. A seeded reset can change the initial view or objects. The frozen episode archive, π0.5 weights and policy server are separate from the StandReady checkpoint.

```text
<scenes>/CloseDrawer/oldL1_S1/seed2_ep0/
|-- result.json                    # navigation_start as world [x, y, yaw]
`-- reference/
    |-- reference.json             # episode_meta and base_world_se2
    `-- physics_initial.npz        # PandaOmron qpos and qvel
```

The evaluator restores the reference kitchen, copies non-robot state by name and initializes the requested arm. It selects the highest-scoring floor point from the 640 × 640 view, applies its world XY with the original atomic task yaw and synchronizes the controllers before manipulation.

```bash
python -m evaluation.robocasa run --checkpoint "$CKPT" --policy "$POLICY" \
  --scenes /path/to/scenes --output outputs/robocasa
python -m evaluation.robocasa score --output outputs/robocasa > outputs/robocasa/summary.json
```

Use a fresh output directory for each run. The [split](protocol.py) contains 710 scenes per arm and 2,130 trials in total. Each task uses ten episodes for each eligible layout/style pair. OpenOven has two pairs, PickPlaceCounterToMicrowave has four, and the other tasks have five each.

The scorer reads `results/<task>/<layout>/<episode>/<arm>/result.json` using only the Python standard library. It reports overall, per-arm, per-task and task-by-arm counts and success fractions. Only successful completed rollouts count as successes. Observation failures, errors and missing trials stay in the denominator. Match the run's `--task`, `--arm` and `--limit` when scoring a subset.
