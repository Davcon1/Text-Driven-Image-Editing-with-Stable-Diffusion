import types

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import ControlNetModel, UNet2DConditionModel

from dgm_edit.editor import Editor


class WordTokenizer:
    model_max_length = 77

    def __init__(self):
        self.vocab = {"<s>": 0, "</s>": 1}
        self.inverse = {0: "<s>", 1: "</s>"}

    def _id(self, word):
        if word not in self.vocab:
            self.vocab[word] = len(self.vocab)
            self.inverse[self.vocab[word]] = word
        return self.vocab[word]

    def encode(self, text):
        return [0] + [self._id(w) for w in text.split(" ") if w] + [1]

    def decode(self, ids):
        return " ".join(self.inverse[i] for i in ids)

    def __call__(self, prompts, **kwargs):
        rows = []
        for prompt in prompts:
            ids = self.encode(prompt)[: self.model_max_length]
            rows.append(ids + [1] * (self.model_max_length - len(ids)))
        return types.SimpleNamespace(input_ids=torch.tensor(rows))


class TinyTextEncoder(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.embed = nn.Embedding(512, dim)

    @property
    def device(self):
        return self.embed.weight.device

    def forward(self, ids):
        return (self.embed(ids),)


class TinyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Conv2d(3, 4, 1)
        self.dec = nn.Conv2d(4, 3, 1)

    @property
    def device(self):
        return self.enc.weight.device

    @property
    def dtype(self):
        return self.enc.weight.dtype

    def encode(self, x):
        z = self.enc(F.avg_pool2d(x, 8))
        return types.SimpleNamespace(latent_dist=types.SimpleNamespace(mean=z))

    def decode(self, z):
        return types.SimpleNamespace(sample=F.interpolate(self.dec(z), scale_factor=8))


def tiny_unet():
    torch.manual_seed(0)
    return UNet2DConditionModel(
        sample_size=32,
        block_out_channels=(32, 32, 32, 32),
        layers_per_block=2,
        cross_attention_dim=32,
        attention_head_dim=8,
        norm_num_groups=8,
    ).eval()


ZERO_INIT = ("controlnet_down_blocks", "controlnet_mid_block", "controlnet_cond_embedding.conv_out")


def tiny_controlnet(unet, seed=None):
    net = ControlNetModel.from_unet(unet).eval()
    if seed is not None:
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in net.named_parameters():
                if name.startswith(ZERO_INIT):
                    p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    return net


@pytest.fixture(scope="session")
def tokenizer():
    return WordTokenizer()


@pytest.fixture(scope="session")
def pipe(tokenizer):
    torch.manual_seed(0)
    return types.SimpleNamespace(
        unet=tiny_unet(),
        vae=TinyVAE().eval(),
        tokenizer=tokenizer,
        text_encoder=TinyTextEncoder().eval(),
    )


@pytest.fixture(scope="session")
def editor(pipe):
    controlnets = {"pose": tiny_controlnet(pipe.unet, seed=1), "depth": tiny_controlnet(pipe.unet, seed=2)}
    return Editor(device="cpu", num_ddim_steps=4, pipe=pipe, controlnets=controlnets)


@pytest.fixture(scope="session")
def image():
    rng = np.random.default_rng(0)
    return (rng.random((256, 256, 3)) * 255).astype(np.uint8)


@pytest.fixture(scope="session")
def cond_image():
    rng = np.random.default_rng(1)
    return (rng.random((256, 256, 3)) * 255).astype(np.uint8)
