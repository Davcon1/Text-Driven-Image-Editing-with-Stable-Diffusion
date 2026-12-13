import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dgm_edit.conditions import CONDITIONS, ConditionStore, has_person
from dgm_edit.data import condition_image_path, load_pie_bench, source_image_path
from dgm_edit.utils import default_device, load_512


def parse_args():
    p = argparse.ArgumentParser(description="Extract pose and depth maps of the PIE-Bench source images.")
    p.add_argument("--data_path", default="data")
    p.add_argument("--output_path", default="output")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    p.add_argument("--categories", nargs="+", default=None)
    p.add_argument("--keys", nargs="+", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default=default_device())
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    samples = load_pie_bench(args.data_path, args.categories, args.keys, args.limit)
    store = ConditionStore(lambda kind, s: condition_image_path(args.output_path, kind, s), args.device)

    people = {}
    for n, sample in enumerate(samples, 1):
        image = load_512(source_image_path(args.data_path, sample))
        for kind in args.conditions:
            cond = store.get(kind, sample, image, overwrite=args.overwrite)
            if kind == "pose":
                people[sample.key] = has_person(cond)
        print(f"[{n}/{len(samples)}] {sample.key}")

    if people:
        path = os.path.join(args.output_path, "conditions", "has_person.json")
        existing = {}
        if os.path.exists(path):
            with open(path) as f:
                existing = json.load(f)
        existing.update(people)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(existing, f, indent=1, sort_keys=True)
        print(f"person detected in {sum(people.values())}/{len(people)} images")


if __name__ == "__main__":
    main()
