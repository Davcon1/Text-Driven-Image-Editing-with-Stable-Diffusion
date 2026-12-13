import torch

from dgm_edit.ddim import DDIMSchedule, ddim_inversion_step, ddim_step, predict_z0


def test_schedule_grid():
    s = DDIMSchedule(num_ddim_steps=50)
    assert s.timesteps[0] == 980
    assert s.timesteps[-1] == 0
    assert len(s.timesteps) == 50
    assert s.ab(-20) == s.ab(0)
    assert 0 < s.ab(980) < s.ab(0) < 1


def test_inversion_step_undoes_ddim_step():
    s = DDIMSchedule()
    z = torch.randn(1, 4, 8, 8)
    eps = torch.randn_like(z)
    for t in (0, 20, 500, 980):
        assert torch.allclose(ddim_step(ddim_inversion_step(z, eps, t, s), eps, t, s), z, atol=1e-5)


def test_predict_z0_recovers_clean_latent():
    s = DDIMSchedule()
    z0 = torch.randn(1, 4, 8, 8)
    eps = torch.randn_like(z0)
    ab = s.ab(400)
    zt = ab ** 0.5 * z0 + (1 - ab) ** 0.5 * eps
    assert torch.allclose(predict_z0(zt, eps, ab), z0, atol=1e-5)
