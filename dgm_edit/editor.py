from dataclasses import dataclass

import torch

from .conditions import CONDITIONS
from .controlnet import SpatialControl, load_controlnet
from .ddim import DDIMSchedule, ddim_inversion, ddim_sample
from .p2p import P2PController, register_attention
from .utils import encode_text, image_to_latent, latent_to_image

BASE_METHODS = (
    "ddim+p2p",
    "directinversion+p2p",
    "controlnet",
    "ddim+controlnet",
    "ddim+p2p+controlnet",
    "directinversion+p2p+controlnet",
)

BASELINE_METHODS = ("ddim+p2p", "directinversion+p2p")

DEFAULT_METHODS = (
    "ddim+p2p",
    "directinversion+p2p",
    "controlnet-pose",
    "controlnet-depth",
    "ddim+controlnet-pose",
    "ddim+controlnet-depth",
    "directinversion+p2p+controlnet-pose",
    "directinversion+p2p+controlnet-depth",
)


@dataclass(frozen=True)
class MethodSpec:
    name: str
    inversion: str | None
    p2p: bool
    condition: str | None


def parse_method(name):
    base, _, condition = name.partition("-")
    if base not in BASE_METHODS:
        raise ValueError(f"unknown method '{name}', bases are {BASE_METHODS}")
    parts = base.split("+")
    uses_control = "controlnet" in parts
    if uses_control and condition not in CONDITIONS:
        raise ValueError(f"'{name}' needs a condition: {', '.join(base + '-' + c for c in CONDITIONS)}")
    if not uses_control and condition:
        raise ValueError(f"'{name}' does not use ControlNet, drop '-{condition}'")
    inversion = parts[0] if parts[0] in ("ddim", "directinversion") else None
    return MethodSpec(name=name, inversion=inversion, p2p="p2p" in parts, condition=condition or None)


class Editor:
    def __init__(self, model_id="CompVis/stable-diffusion-v1-4", device="cuda", dtype=torch.float32,
                 num_ddim_steps=50, guidance_scale=7.5, controlnet_scale=1.0,
                 pipe=None, controlnets=None, controlnet_ids=None):
        if pipe is None:
            from diffusers import StableDiffusionPipeline

            pipe = StableDiffusionPipeline.from_pretrained(
                model_id, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False
            ).to(device)
        self.unet = pipe.unet
        self.vae = pipe.vae
        self.tokenizer = pipe.tokenizer
        self.text_encoder = pipe.text_encoder
        self.device = device
        self.dtype = dtype
        self.sched = DDIMSchedule(num_ddim_steps=num_ddim_steps)
        self.guidance_scale = guidance_scale
        self.controlnet_scale = controlnet_scale
        self.controlnets = dict(controlnets or {})
        self.controlnet_ids = dict(controlnet_ids or {})

    def controlnet(self, kind):
        if kind not in self.controlnets:
            self.controlnets[kind] = load_controlnet(kind, self.device, self.dtype, self.controlnet_ids.get(kind))
        return self.controlnets[kind]

    def latent_shape(self):
        size = self.unet.config.sample_size
        return (1, self.unet.config.in_channels, size, size)

    @torch.no_grad()
    def __call__(self, method, image, src_prompt, tgt_prompt, blend_words=None, eq_word=None, eq_value=2.0,
                 cross_replace=0.4, self_replace=0.6, cond_image=None, seed=0):
        spec = parse_method(method) if isinstance(method, str) else method

        control = None
        if spec.condition is not None:
            if cond_image is None:
                raise ValueError(f"'{spec.name}' needs a {spec.condition} map")
            control = SpatialControl(self.controlnet(spec.condition), cond_image, self.controlnet_scale)

        cond = encode_text(self.tokenizer, self.text_encoder, [src_prompt, tgt_prompt]).to(self.dtype)
        uncond = encode_text(self.tokenizer, self.text_encoder, ["", ""]).to(self.dtype)
        register_attention(self.unet, None)

        if spec.inversion is None:
            noise = torch.randn(self.latent_shape(), generator=torch.Generator().manual_seed(seed))
            z = ddim_sample(self.unet, noise.to(self.device, self.dtype), uncond[1:], cond[1:],
                            self.sched, self.guidance_scale, control)
            return None, latent_to_image(self.vae, z)[0]

        z0 = image_to_latent(self.vae, image)
        path = ddim_inversion(self.unet, z0, cond[:1], self.sched, control)

        controller = None
        if spec.p2p:
            controller = P2PController(
                src_prompt, tgt_prompt, self.tokenizer,
                num_steps=self.sched.num_steps,
                cross_replace=cross_replace, self_replace=self_replace,
                blend_words=blend_words, eq_word=eq_word, eq_value=eq_value,
                device=self.device,
            )
            register_attention(self.unet, controller)

        def callback(i, z):
            if spec.inversion == "directinversion":
                z_star = path[len(path) - 2 - i]
                offset = z_star - z[:1]
                z = torch.cat([z[:1] + offset, z[1:]])
            if controller is not None:
                z = controller.step_callback(z)
            return z

        try:
            z = ddim_sample(self.unet, path[-1].repeat(2, 1, 1, 1), uncond, cond,
                            self.sched, self.guidance_scale, control, callback)
        finally:
            register_attention(self.unet, None)

        recon, edited = latent_to_image(self.vae, z)
        return recon, edited
