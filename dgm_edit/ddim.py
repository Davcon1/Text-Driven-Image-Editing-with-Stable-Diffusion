import math

import torch


class DDIMSchedule:
    def __init__(self, num_ddim_steps=50, num_train_steps=1000, beta_start=0.00085, beta_end=0.012):
        betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, num_train_steps, dtype=torch.float64) ** 2
        self.alpha_bar = torch.cumprod(1.0 - betas, dim=0)
        self.final_alpha_bar = self.alpha_bar[0]
        self.num_steps = num_ddim_steps
        self.delta = num_train_steps // num_ddim_steps
        self.timesteps = [i * self.delta for i in reversed(range(num_ddim_steps))]

    def ab(self, t):
        return float(self.alpha_bar[t]) if t >= 0 else float(self.final_alpha_bar)


def predict_z0(z_t, eps, ab_t):
    return (z_t - math.sqrt(1.0 - ab_t) * eps) / math.sqrt(ab_t)


def ddim_step(z_t, eps, t, sched):
    ab_t, ab_prev = sched.ab(t), sched.ab(t - sched.delta)
    z0_hat = predict_z0(z_t, eps, ab_t)
    return math.sqrt(ab_prev) * z0_hat + math.sqrt(1.0 - ab_prev) * eps


def ddim_inversion_step(z_prev, eps, t, sched):
    ab_prev, ab_t = sched.ab(t - sched.delta), sched.ab(t)
    z0_hat = predict_z0(z_prev, eps, ab_prev)
    return math.sqrt(ab_t) * z0_hat + math.sqrt(1.0 - ab_t) * eps


def predict_noise(unet, z, t, context, control=None):
    if control is None:
        return unet(z, t, encoder_hidden_states=context).sample
    down, mid = control(z, t, context)
    return unet(
        z,
        t,
        encoder_hidden_states=context,
        down_block_additional_residuals=down,
        mid_block_additional_residual=mid,
    ).sample


def cfg_eps(unet, z, t, uncond, cond, guidance_scale, control=None):
    out = predict_noise(unet, torch.cat([z, z]), t, torch.cat([uncond, cond]), control)
    eps_u, eps_c = out.chunk(2)
    return eps_u + guidance_scale * (eps_c - eps_u)


@torch.no_grad()
def ddim_inversion(unet, z0, cond, sched, control=None):
    path = [z0]
    z = z0
    for t in reversed(sched.timesteps):
        eps = predict_noise(unet, z, t, cond, control)
        z = ddim_inversion_step(z, eps, t, sched)
        path.append(z)
    return path


@torch.no_grad()
def ddim_sample(unet, z, uncond, cond, sched, guidance_scale, control=None, callback=None):
    for i, t in enumerate(sched.timesteps):
        eps = cfg_eps(unet, z, t, uncond, cond, guidance_scale, control)
        z = ddim_step(z, eps, t, sched)
        if callback is not None:
            z = callback(i, z)
    return z
