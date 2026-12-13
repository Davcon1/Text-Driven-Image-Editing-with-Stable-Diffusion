import numpy as np
import torch

CONTROLNET_MODELS = {
    "pose": "lllyasviel/control_v11p_sd15_openpose",
    "depth": "lllyasviel/control_v11f1p_sd15_depth",
}


def load_controlnet(kind, device="cuda", dtype=torch.float32, model_id=None):
    from diffusers import ControlNetModel

    model_id = model_id or CONTROLNET_MODELS[kind]
    return ControlNetModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()


def control_tensor(cond_image, device, dtype):
    image = torch.from_numpy(np.ascontiguousarray(cond_image)).float() / 255.0
    return image.permute(2, 0, 1).unsqueeze(0).to(device, dtype)


class SpatialControl:
    def __init__(self, controlnet, cond_image, scale=1.0):
        self.controlnet = controlnet
        self.scale = scale
        self.image = control_tensor(cond_image, controlnet.device, controlnet.dtype)

    def __call__(self, z, t, context):
        return self.controlnet(
            z,
            t,
            encoder_hidden_states=context,
            controlnet_cond=self.image.expand(z.shape[0], -1, -1, -1),
            conditioning_scale=self.scale,
            return_dict=False,
        )
