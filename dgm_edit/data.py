import json
import os
from dataclasses import dataclass

import numpy as np

EDIT_TYPES = {
    "0": "random",
    "1": "change object",
    "2": "add object",
    "3": "delete object",
    "4": "change content",
    "5": "change pose",
    "6": "change color",
    "7": "change material",
    "8": "change background",
    "9": "change style",
}


@dataclass(frozen=True)
class Sample:
    key: str
    image_path: str
    category: str
    src_prompt: str
    tgt_prompt: str
    blend_words: tuple | None
    eq_word: str | None
    mask_rle: tuple


def clean_prompt(prompt):
    return prompt.replace("[", "").replace("]", "")


def decode_mask(rle, shape=(512, 512)):
    n = shape[0] * shape[1]
    flat = np.zeros(n, dtype=np.float32)
    for start, length in zip(rle[0::2], rle[1::2]):
        flat[start:start + max(0, min(length, n - start))] = 1.0
    mask = flat.reshape(shape)
    mask[0, :] = 1.0
    mask[-1, :] = 1.0
    mask[:, 0] = 1.0
    mask[:, -1] = 1.0
    return mask


def load_pie_bench(data_path, categories=None, keys=None, limit=None):
    with open(os.path.join(data_path, "mapping_file.json")) as f:
        annotations = json.load(f)
    categories = None if categories is None else {str(c) for c in categories}
    keys = None if not keys else set(keys)
    samples = []
    for key, item in annotations.items():
        if categories is not None and str(item["editing_type_id"]) not in categories:
            continue
        if keys is not None and key not in keys:
            continue
        words = item.get("blended_word", "").split(" ") if item.get("blended_word") else []
        blend = (words[0], words[1]) if len(words) >= 2 else None
        samples.append(Sample(
            key=key,
            image_path=item["image_path"],
            category=str(item["editing_type_id"]),
            src_prompt=clean_prompt(item["original_prompt"]),
            tgt_prompt=clean_prompt(item["editing_prompt"]),
            blend_words=blend,
            eq_word=blend[1] if blend else None,
            mask_rle=tuple(item.get("mask", [])),
        ))
        if limit is not None and len(samples) >= limit:
            break
    return samples


def source_image_path(data_path, sample):
    return os.path.join(data_path, "annotation_images", sample.image_path)


def output_image_path(output_path, method, sample):
    stem = os.path.splitext(sample.image_path)[0]
    return os.path.join(output_path, method, "annotation_images", stem + ".png")


def condition_image_path(output_path, kind, sample):
    stem = os.path.splitext(sample.image_path)[0]
    return os.path.join(output_path, "conditions", kind, stem + ".png")
