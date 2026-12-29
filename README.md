# StandReady

[![Paper on arXiv](https://img.shields.io/badge/arXiv-2612.44096-b31b1b.svg)](https://arxiv.org/abs/2612.44096)

StandReady predicts where a mobile robot should stand to carry out a manipulation instruction. It takes an egocentric image, scene and floor point clouds, language, and robot geometry as input. It predicts a standing score, yaw, and yaw validity at each floor point.

[![StandReady framework showing standing affordance prediction on the left and feasibility-guided refinement on the right](docs/framework.png)](docs/framework.png)

*StandReady predicts a base position and orientation from the scene and instruction (left). During training, reference arm trajectories help refine the supervision for candidate standing poses (right).*

This release includes **15-task multi-arm training and [RoboCasa evaluation](evaluation/robocasa/README.md)** for Panda, Kinova3, and UR5e. Training uses precomputed supervision and requires the prepared dataset described below. Dataset generation and online feasibility refinement are outside this release.

## Pretrained weights

**For non-commercial academic research only.** See the [model weights license](WEIGHTS_LICENSE.md) before downloading.

Download [standready.pt](https://github.com/G-SEI-Lab/StandReady/releases/download/v1.0/standready.pt) from the main RoboCasa experiment. The checkpoint includes the standing predictor, learned query tokens, Q-Former LoRA weights and geometry for all three arms. Inference requires the frozen InstructBLIP backbone and processor, but no training dataset.

From the repository root, download the checkpoint and verify its SHA-256 digest.

```bash
mkdir -p assets
curl -fL --retry 3 -o assets/standready.pt \
  https://github.com/G-SEI-Lab/StandReady/releases/download/v1.0/standready.pt
echo "d26763facb93f63cc12d7c7fdfcce93a9124011ca5c0084833123f0600f9d955  assets/standready.pt" | sha256sum -c -
```

Follow the [RoboCasa installation guide](evaluation/robocasa/README.md#install) and [InstructBLIP setup](#instructblip). With the evaluation environment active, run one prediction without a manipulation policy server.

```bash
python -m evaluation.robocasa predict --checkpoint assets/standready.pt \
  --task CloseDrawer --arm Panda --limit 1 --output outputs/check
```

Check `outputs/check/results/CloseDrawer/oldL1_S1/seed2_ep0/Panda/prediction.json` for the predicted standing position and the task's initial yaw in `target_se2`. Use a fresh output directory for each run.

## RoboCasa evaluation

Use a separate Python 3.11 environment with the [RoboCasa requirements](evaluation/robocasa/requirements.txt). The [evaluation guide](evaluation/robocasa/README.md) covers a single standing prediction, closed-loop manipulation with an external π0.5 policy, and success-rate reporting for all 2,130 trials.

## Training environment

The reference environment uses Linux, Python 3.10, PyTorch 2.4.1 with CUDA 12.4, and NVIDIA GPUs with BF16 support. The default launcher uses four GPUs on one host with NCCL. The PointNet++ operations are implemented in PyTorch.

```bash
git clone https://github.com/G-SEI-Lab/StandReady.git
cd StandReady
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python train.py --cfg job --resolve
```

The last command prints the configuration without starting training or loading data. TensorBoard logging is on by default. Weights & Biases is optional and disabled.

## Prepare inputs

### Dataset

Place the prepared schema-3 release under `data/dataset/`, or pass `data.data_root=/absolute/path/to/dataset` to the launcher. The root must contain the following files and directories.

```text
data/dataset/
|-- READY.json
|-- dataset_manifest.json
|-- validation.json
|-- protocol.json
|-- robot_geometry.json
|-- train.jsonl
|-- test.jsonl
|-- inputs/{train,test}/     # observation NPZ files
`-- records/{train,test}/    # paired target NPZ files
```

Each JSONL row pairs a source observation with its labels for the three arms in the order Panda, Kinova3, UR5e. Keep the original indices intact. The reader checks manifest and record hashes and resolves the `inputs/` suffix under the configured dataset root. For records without embedded RGB, also provide `observations/<relative path>/rgb.png` under that root, matching the index and image checksum.

The reference split contains 80,000 training and 20,880 held-out observations. These are supervised data splits. Validation metrics here measure standing prediction, not rollout success.

### InstructBLIP

Use the original visual/Q-Former bundle and processor if available. Alternatively, extract them from an authorized copy of `Salesforce/instructblip-vicuna-7b`. This step loads the full pretrained model on the host and saves only the visual encoder, Q-Former, query tokens, configuration, and processor.

```bash
python tools/prepare_backbone.py --model_name /path/to/local/instructblip-vicuna-7b --local_files_only
sha256sum assets/visual_qformer.pt
```

The default paths are `assets/visual_qformer.pt` and `assets/processor/`. The reference bundle digest is pinned in [conf/standready.yaml](conf/standready.yaml). A locally serialized bundle may have a different digest. For a bundle you generated yourself from a trusted source, set `qformer.bundle_sha256` in the config to its printed SHA-256 before training. Keep that value fixed for later runs. Never load an untrusted checkpoint.

## Start training

Run a one-step check on one GPU first. It performs one optimizer update and one validation batch and writes a separate run.

```bash
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 bash train.sh \
  exp_name=smoke batch_size=3 eval_batch_size=3 accum_steps=1 \
  num_workers=0 eval_num_workers=0 debug.train_sources=3 debug.eval_sources=3 \
  debug.max_train_batches=1 debug.max_eval_batches=1 debug.stop_after_epoch=1
```

Launch the full run from the repository root.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 bash train.sh
```

The [StandReady model](model/standready.py) shares one visual and language encoding across the valid arms of each observation. The [standing predictor](model/predictor.py) combines point features with robot geometry and uses FiLM in the floor decoder. The [training objectives](losses/affordance.py) are Smooth L1 for affordance, binary cross-entropy for yaw validity and cosine loss for yaw, with task-arm balancing.

The reference recipe uses seed 42, 16 epochs, 16,384 scene points and 8,192 floor points. The vision encoder stays frozen. Training updates the standing predictor, 32 query embeddings, and rank-16 LoRA adapters in the Q-Former linear layers.

Both batch sizes count **global arm slots**. Each observation contributes three slots before invalid labels are masked. The default 84 slots give seven observations per GPU on four GPUs. Two accumulation steps give 168 nominal slots per optimizer update. When changing the GPU count, set both batch sizes to multiples of three times the number of processes. Reduce `micro_batch_sources` to lower peak memory while retaining the logical batch size.

## Outputs and resume

Each experiment writes to `runs/<exp_name>/`. The directory contains the resolved configuration, source snapshot, provenance, per-epoch metrics, TensorBoard events, and checkpoints for the latest epoch, best macro Pearson correlation, and lowest macro stance error. Keep the pretrained bundle alongside compact checkpoints.

| Checkpoint | Selection |
| --- | --- |
| `standready_latest.pt` | Last completed epoch, used by `resume=true` |
| `standready_best_macro_pearson.pt` | Highest macro Pearson correlation |
| `standready_best_macro_stance.pt` | Lowest macro stance error |

Resume checks the saved training signature, including the source and configuration. To resume a run created with an earlier code revision, use that revision.

```bash
tensorboard --logdir runs/standready/tensorboard
```

Use a new experiment name for a fresh run. To resume the four-GPU example at the last saved epoch boundary, keep the same source, data, backbone, training settings, and process count.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 bash train.sh resume=true
```

## License

The StandReady source code is available under the [MIT License](LICENSE). The released [model weights](WEIGHTS_LICENSE.md) are licensed separately for **non-commercial academic research only**.

Third-party code, pretrained models and datasets retain their own terms. See the [third-party notices](THIRD_PARTY_NOTICES.md) and the [InstructBLIP model card](https://huggingface.co/Salesforce/instructblip-vicuna-7b).

## Citation

If you use StandReady in your research, please cite [our paper](https://arxiv.org/abs/2612.44096).

```bibtex
@misc{wu2026wheretostand,
  title         = {Where to Stand for Manipulation: Affordance Prediction and Feasibility-Guided Standing Refinement for Last-Meter Mobile Manipulation},
  author        = {Wu, Zehao and Chen, Shoubin and Wu, Xiandong and Zhang, Kai and Li, Qingquan},
  year          = {2026},
  eprint        = {2612.44096},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.44096}
}
```
