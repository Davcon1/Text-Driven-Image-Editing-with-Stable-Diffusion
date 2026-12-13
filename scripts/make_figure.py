import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dgm_edit.data import EDIT_TYPES, condition_image_path, load_pie_bench, output_image_path, source_image_path
from dgm_edit.editor import DEFAULT_METHODS
from dgm_edit.plotting import image_grid
from dgm_edit.utils import load_512, load_rgb, split_panel


def parse_args():
    p = argparse.ArgumentParser(description="Qualitative comparison grid: one row per image, one column per method.")
    p.add_argument("--data_path", default="data")
    p.add_argument("--output_path", default="output")
    p.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    p.add_argument("--keys", nargs="+", default=None)
    p.add_argument("--categories", nargs="+", default=None)
    p.add_argument("--per_category", type=int, default=1)
    p.add_argument("--conditions", nargs="*", default=["pose", "depth"])
    p.add_argument("--show_recon", action="store_true")
    p.add_argument("--out", default=None)
    return p.parse_args()


def pick_samples(args):
    samples = load_pie_bench(args.data_path, args.categories, args.keys)
    if args.keys:
        order = {k: i for i, k in enumerate(args.keys)}
        return sorted(samples, key=lambda s: order[s.key])
    picked, counts = [], {}
    for s in samples:
        if counts.get(s.category, 0) >= args.per_category:
            continue
        if all(os.path.exists(output_image_path(args.output_path, m, s)) for m in args.methods):
            picked.append(s)
            counts[s.category] = counts.get(s.category, 0) + 1
    return picked


def main():
    args = parse_args()
    samples = pick_samples(args)
    if not samples:
        raise SystemExit("no image has outputs for all requested methods")

    titles = ["source"] + [f"{c} map" for c in args.conditions]
    for m in args.methods:
        if args.show_recon:
            titles.append(f"{m}\nreconstruction")
        titles.append(m.replace("+", "+\n", 1) if len(m) > 22 else m)

    rows, labels = [], []
    for s in samples:
        row = [load_512(source_image_path(args.data_path, s))]
        for kind in args.conditions:
            path = condition_image_path(args.output_path, kind, s)
            row.append(load_rgb(path) if os.path.exists(path) else None)
        for m in args.methods:
            path = output_image_path(args.output_path, m, s)
            parts = split_panel(load_rgb(path)) if os.path.exists(path) else [None, None, None]
            if args.show_recon:
                row.append(parts[1] if m.split("-")[0] != "controlnet" else None)
            row.append(parts[-1])
        rows.append(row)
        labels.append(f"[{EDIT_TYPES.get(s.category, s.category)}] {s.src_prompt} -> {s.tgt_prompt}")

    out = args.out or os.path.join(args.output_path, "results", "qualitative.png")
    image_grid(rows, titles, out, row_titles=labels)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
