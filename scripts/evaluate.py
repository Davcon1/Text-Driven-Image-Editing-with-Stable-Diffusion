import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dgm_edit.data import decode_mask, load_pie_bench, output_image_path, source_image_path
from dgm_edit.editor import parse_method
from dgm_edit.metrics import EditMetrics, depth_l1, pose_pck
from dgm_edit.utils import default_device, load_512, load_rgb, split_panel

FIELDS = [
    "key", "category", "has_person",
    "ssim_unedit", "lpips_unedit", "psnr_unedit", "clip_whole", "clip_edit",
    "recon_psnr", "recon_ssim", "recon_lpips",
    "pose_pck", "depth_l1",
]
METRICS = ("ssim", "lpips", "psnr", "clip")


def parse_args():
    p = argparse.ArgumentParser(description="Compute PIE-Bench metrics for every method in the output folder.")
    p.add_argument("--data_path", default="data")
    p.add_argument("--output_path", default="output")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--metrics", nargs="+", default=list(METRICS), choices=METRICS)
    p.add_argument("--categories", nargs="+", default=None)
    p.add_argument("--keys", nargs="+", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--condition_metrics", action="store_true")
    p.add_argument("--device", default=default_device())
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def discover_methods(output_path):
    methods = []
    for name in sorted(os.listdir(output_path)):
        if not os.path.isdir(os.path.join(output_path, name, "annotation_images")):
            continue
        try:
            parse_method(name)
        except ValueError:
            continue
        methods.append(name)
    return methods


def finished_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {row["key"] for row in csv.DictReader(f)}


def fmt(value):
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def main():
    args = parse_args()
    methods = args.methods or discover_methods(args.output_path)
    if not methods:
        raise SystemExit(f"no method outputs found in {args.output_path}")
    samples = load_pie_bench(args.data_path, args.categories, args.keys, args.limit)

    people_path = os.path.join(args.output_path, "conditions", "has_person.json")
    people = {}
    if os.path.exists(people_path):
        with open(people_path) as f:
            people = json.load(f)

    metrics = EditMetrics(args.device)
    pose = depth = None
    if args.condition_metrics:
        from dgm_edit.conditions import DepthEstimator, PoseEstimator

        pose = PoseEstimator(args.device)
        depth = DepthEstimator(args.device)

    metrics_dir = os.path.join(args.output_path, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    files, writers, done = {}, {}, {}
    for method in methods:
        path = os.path.join(metrics_dir, f"{method}.csv")
        if args.overwrite and os.path.exists(path):
            os.remove(path)
        done[method] = finished_keys(path)
        new_file = not os.path.exists(path)
        files[method] = open(path, "a", newline="")
        writers[method] = csv.DictWriter(files[method], fieldnames=FIELDS, restval="")
        if new_file:
            writers[method].writeheader()

    try:
        for n, sample in enumerate(samples, 1):
            todo = [
                m for m in methods
                if sample.key not in done[m] and os.path.exists(output_image_path(args.output_path, m, sample))
            ]
            if not todo:
                continue
            source = load_512(source_image_path(args.data_path, sample))
            mask = decode_mask(sample.mask_rle)
            src_people = pose.keypoints(source) if pose else None
            src_depth = depth.depth(source) if depth else None
            person = people.get(sample.key)
            if person is None and src_people is not None:
                person = len(src_people) > 0

            for method in todo:
                spec = parse_method(method)
                parts = split_panel(load_rgb(output_image_path(args.output_path, method, sample)))
                edited = parts[-1]
                row = {"key": sample.key, "category": sample.category,
                       "has_person": "" if person is None else int(person)}
                row.update(metrics.edit_scores(source, edited, mask, sample.tgt_prompt, use=args.metrics))
                if spec.inversion is not None and len(parts) == 3:
                    row.update(metrics.recon_scores(source, parts[1], use=args.metrics))
                if pose is not None:
                    row["pose_pck"] = pose_pck(src_people, pose.keypoints(edited))
                if depth is not None:
                    row["depth_l1"] = depth_l1(src_depth, depth.depth(edited))
                writers[method].writerow({k: fmt(v) for k, v in row.items()})
                files[method].flush()
            print(f"[{n}/{len(samples)}] {sample.key}: {', '.join(todo)}")
    finally:
        for f in files.values():
            f.close()


if __name__ == "__main__":
    main()
