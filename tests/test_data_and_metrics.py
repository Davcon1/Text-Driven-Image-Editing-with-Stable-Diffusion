import json

import numpy as np

from dgm_edit.data import clean_prompt, decode_mask, load_pie_bench, output_image_path
from dgm_edit.metrics import EditMetrics, depth_l1, pose_pck
from dgm_edit.utils import split_panel


def naive_decode(rle, shape=(512, 512)):
    n = shape[0] * shape[1]
    flat = np.zeros(n)
    for i in range(0, len(rle), 2):
        for j in range(min(rle[i + 1], n - rle[i])):
            flat[rle[i] + j] = 1
    m = flat.reshape(shape)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = 1
    return m


def test_mask_decoding_matches_reference():
    rle = [1000, 300, 70000, 5000, 262000, 500]
    assert np.array_equal(decode_mask(rle), naive_decode(rle))


def test_load_pie_bench(tmp_path):
    mapping = {
        "000000000000": {
            "image_path": "0_random_140/000000000000.jpg",
            "original_prompt": "a [cat] sitting on a couch",
            "editing_prompt": "a [tiger] sitting on a couch",
            "editing_instruction": "",
            "editing_type_id": "0",
            "blended_word": "cat tiger",
            "mask": [100, 50],
        },
        "100000000001": {
            "image_path": "1_change_object_80/100000000001.jpg",
            "original_prompt": "a house",
            "editing_prompt": "a castle",
            "editing_instruction": "",
            "editing_type_id": "1",
            "blended_word": "",
            "mask": [],
        },
    }
    (tmp_path / "mapping_file.json").write_text(json.dumps(mapping))
    samples = load_pie_bench(str(tmp_path))
    assert len(samples) == 2
    assert samples[0].src_prompt == "a cat sitting on a couch"
    assert samples[0].blend_words == ("cat", "tiger") and samples[0].eq_word == "tiger"
    assert samples[1].blend_words is None
    assert [s.key for s in load_pie_bench(str(tmp_path), categories=["1"])] == ["100000000001"]
    assert output_image_path("out", "ddim+p2p", samples[0]).endswith("0_random_140/000000000000.png")
    assert clean_prompt("[a] b") == "a b"


def test_masked_metrics_ignore_the_edited_region():
    rng = np.random.default_rng(0)
    src = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    edited = src.copy()
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[16:48, 16:48] = 1
    edited[16:48, 16:48] = 0
    m = EditMetrics(device="cpu")
    assert m.ssim(src, edited, 1 - mask) > 0.999
    assert m.ssim(src, edited) < 0.99
    assert m.psnr(src, src) > 80


def test_pose_pck():
    person = np.array([[0.5, 0.5], [0.6, 0.6], [np.nan, np.nan]], dtype=np.float32)
    assert pose_pck([person], [person]) == 1.0
    assert pose_pck([person], [person + 0.2]) == 0.0
    assert pose_pck([person], []) == 0.0
    half = person.copy()
    half[1] = np.nan
    assert pose_pck([person], [half]) == 0.5
    assert np.isnan(pose_pck([], [person]))


def test_depth_l1():
    a = np.zeros((4, 4))
    b = np.ones((4, 4))
    keep = np.zeros((4, 4))
    keep[:2] = 1
    assert depth_l1(a, b) == 1.0
    assert depth_l1(a, a) == 0.0
    assert depth_l1(a, b, keep) == 1.0


def test_split_panel():
    panel = np.zeros((512, 1536, 3), dtype=np.uint8)
    panel[:, 1024:] = 7
    parts = split_panel(panel)
    assert len(parts) == 3 and parts[2].min() == 7
