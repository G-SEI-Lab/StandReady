from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import InstructBlipForConditionalGeneration, InstructBlipProcessor


def get_dtype(name: str):
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        default="Salesforce/instructblip-vicuna-7b",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="assets/visual_qformer.pt",
    )
    parser.add_argument(
        "--processor_out",
        type=str,
        default="assets/processor",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    processor_out = Path(args.processor_out)
    processor_out.mkdir(parents=True, exist_ok=True)

    torch_dtype = get_dtype(args.dtype)

    print(f"[INFO] Loading InstructBLIP: {args.model_name}")
    processor = InstructBlipProcessor.from_pretrained(
        args.model_name,
        use_fast=False,
        local_files_only=args.local_files_only,
    )

    model = InstructBlipForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        local_files_only=args.local_files_only,
    )

    print("[INFO] Saving processor...")
    processor.save_pretrained(processor_out)

    print("[INFO] Extracting vision_model + qformer + query_tokens...")
    payload = {
        "model_name": args.model_name,
        "config": model.config.to_dict(),
        "vision_model": {
            k: v.detach().cpu()
            for k, v in model.vision_model.state_dict().items()
        },
        "qformer": {
            k: v.detach().cpu()
            for k, v in model.qformer.state_dict().items()
        },
        "query_tokens": model.query_tokens.detach().cpu(),
        "dtype": args.dtype,
        "feature_type": "instructblip_visual_qformer_instruction_conditioned",
        "num_query_tokens": int(model.query_tokens.shape[1]),
        "q_dim": int(model.query_tokens.shape[2]),
    }

    torch.save(payload, out_path)
    print(f"[DONE] Saved reduced InstructBLIP Q-former bundle to: {out_path}")
    print(f"[DONE] Saved processor to: {processor_out}")


if __name__ == "__main__":
    main()
