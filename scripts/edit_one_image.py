import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dgm_edit.conditions import build_estimator
from dgm_edit.editor import DEFAULT_METHODS, Editor, parse_method
from dgm_edit.plotting import image_grid
from dgm_edit.utils import default_device, load_512, save_image, setup_seed

DTYPES = {"float32": torch.float32, "float16": torch.float16}


def parse_args():
    p = argparse.ArgumentParser(description="Edit one image with several methods and save a comparison.")
    p.add_argument("--image", required=True)
    p.add_argument("--src_prompt", required=True)
    p.add_argument("--tgt_prompt", required=True)
    p.add_argument("--blend", nargs=2, default=None, metavar=("SRC_WORD", "TGT_WORD"))
    p.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    p.add_argument("--out_dir", default="single_edit")
    p.add_argument("--model_id", default="CompVis/stable-diffusion-v1-4")
    p.add_argument("--num_ddim_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--controlnet_scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
    p.add_argument("--device", default=default_device())
    return p.parse_args()


def main():
    args = parse_args()
    specs = [parse_method(m) for m in args.methods]
    image = load_512(args.image)
    editor = Editor(model_id=args.model_id, device=args.device, dtype=DTYPES[args.dtype],
                    num_ddim_steps=args.num_ddim_steps, guidance_scale=args.guidance_scale,
                    controlnet_scale=args.controlnet_scale)

    conditions = {}
    for kind in sorted({s.condition for s in specs if s.condition}):
        conditions[kind] = build_estimator(kind, args.device)(image)
        save_image(os.path.join(args.out_dir, f"condition_{kind}.png"), conditions[kind])

    row, titles = [image], ["source"]
    for kind, cond in conditions.items():
        row.append(cond)
        titles.append(f"{kind} map")
    for spec in specs:
        setup_seed(args.seed)
        _, edited = editor(
            spec, image, args.src_prompt, args.tgt_prompt,
            blend_words=tuple(args.blend) if args.blend else None,
            eq_word=args.blend[1] if args.blend else None,
            cond_image=conditions.get(spec.condition), seed=args.seed,
        )
        save_image(os.path.join(args.out_dir, f"{spec.name}.png"), edited)
        row.append(edited)
        titles.append(spec.name.replace("+", "+\n", 1) if len(spec.name) > 22 else spec.name)
        print(f"done {spec.name}")

    path = image_grid([row], titles, os.path.join(args.out_dir, "comparison.png"),
                      row_titles=[f"{args.src_prompt} -> {args.tgt_prompt}"])
    print(f"saved {path}")


if __name__ == "__main__":
    main()
