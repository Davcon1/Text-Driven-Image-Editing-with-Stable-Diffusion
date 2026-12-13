import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dgm_edit.conditions import ConditionStore
from dgm_edit.data import condition_image_path, load_pie_bench, output_image_path, source_image_path
from dgm_edit.editor import DEFAULT_METHODS, Editor, parse_method
from dgm_edit.utils import default_device, load_512, save_image, setup_seed

DTYPES = {"float32": torch.float32, "float16": torch.float16}


def parse_args():
    p = argparse.ArgumentParser(description="Run editing methods on PIE-Bench.")
    p.add_argument("--data_path", default="data")
    p.add_argument("--output_path", default="output")
    p.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    p.add_argument("--categories", nargs="+", default=None)
    p.add_argument("--keys", nargs="+", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--model_id", default="CompVis/stable-diffusion-v1-4")
    p.add_argument("--pose_controlnet", default=None)
    p.add_argument("--depth_controlnet", default=None)
    p.add_argument("--num_ddim_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--cross_replace", type=float, default=0.4)
    p.add_argument("--self_replace", type=float, default=0.6)
    p.add_argument("--eq_value", type=float, default=2.0)
    p.add_argument("--controlnet_scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
    p.add_argument("--device", default=default_device())
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def main():
    args = parse_args()
    specs = [parse_method(m) for m in args.methods]
    samples = load_pie_bench(args.data_path, args.categories, args.keys, args.limit)
    os.makedirs(args.output_path, exist_ok=True)
    with open(os.path.join(args.output_path, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    controlnet_ids = {k: v for k, v in (("pose", args.pose_controlnet), ("depth", args.depth_controlnet)) if v}
    editor = Editor(
        model_id=args.model_id,
        device=args.device,
        dtype=DTYPES[args.dtype],
        num_ddim_steps=args.num_ddim_steps,
        guidance_scale=args.guidance_scale,
        controlnet_scale=args.controlnet_scale,
        controlnet_ids=controlnet_ids,
    )
    store = ConditionStore(lambda kind, s: condition_image_path(args.output_path, kind, s), args.device)

    timing_path = os.path.join(args.output_path, "timing.csv")
    new_file = not os.path.exists(timing_path)
    with open(timing_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["key", "method", "seconds"])
        for n, sample in enumerate(samples, 1):
            image = None
            for spec in specs:
                save_path = output_image_path(args.output_path, spec.name, sample)
                if os.path.exists(save_path) and not args.overwrite:
                    continue
                if image is None:
                    image = load_512(source_image_path(args.data_path, sample))
                cond = store.get(spec.condition, sample, image) if spec.condition else None

                setup_seed(args.seed)
                synchronize(args.device)
                start = time.perf_counter()
                recon, edited = editor(
                    spec, image, sample.src_prompt, sample.tgt_prompt,
                    blend_words=sample.blend_words, eq_word=sample.eq_word, eq_value=args.eq_value,
                    cross_replace=args.cross_replace, self_replace=args.self_replace,
                    cond_image=cond, seed=args.seed,
                )
                synchronize(args.device)
                seconds = time.perf_counter() - start

                middle = recon if recon is not None else cond
                save_image(save_path, np.concatenate([image, middle, edited], axis=1))
                writer.writerow([sample.key, spec.name, f"{seconds:.3f}"])
                f.flush()
                print(f"[{n}/{len(samples)}] {sample.key} {spec.name}: {seconds:.1f}s")


if __name__ == "__main__":
    main()
