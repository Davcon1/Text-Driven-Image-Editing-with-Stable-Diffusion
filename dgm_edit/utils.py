import os
import random

import numpy as np
import torch
from PIL import Image

LATENT_SCALE = 0.18215


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def setup_seed(seed=1234):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_512(image_path):
    image = np.array(Image.open(image_path).convert("RGB"))
    h, w, _ = image.shape
    if h < w:
        off = (w - h) // 2
        image = image[:, off:off + h]
    elif w < h:
        off = (h - w) // 2
        image = image[off:off + w]
    if image.shape[:2] != (512, 512):
        image = np.array(Image.fromarray(image).resize((512, 512), Image.BICUBIC))
    return np.ascontiguousarray(image)


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def save_image(path, image):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    Image.fromarray(image).save(path)


def split_panel(panel, size=512):
    return [panel[:, i:i + size] for i in range(0, panel.shape[1], size)]


@torch.no_grad()
def image_to_latent(vae, image):
    x = torch.from_numpy(image).float() / 127.5 - 1.0
    x = x.permute(2, 0, 1).unsqueeze(0).to(vae.device, vae.dtype)
    return vae.encode(x).latent_dist.mean * LATENT_SCALE


@torch.no_grad()
def latent_to_image(vae, z0):
    x = vae.decode(z0.to(vae.dtype) / LATENT_SCALE).sample
    x = (x / 2 + 0.5).clamp(0, 1)
    return (x.permute(0, 2, 3, 1).float().cpu().numpy() * 255).round().astype(np.uint8)


@torch.no_grad()
def encode_text(tokenizer, text_encoder, prompts):
    tokens = tokenizer(
        prompts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    return text_encoder(tokens.input_ids.to(text_encoder.device))[0]
