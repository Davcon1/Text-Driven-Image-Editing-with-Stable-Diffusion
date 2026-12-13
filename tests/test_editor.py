import numpy as np
import pytest
import torch

from dgm_edit.controlnet import SpatialControl
from dgm_edit.ddim import ddim_inversion
from dgm_edit.editor import BASE_METHODS, DEFAULT_METHODS, parse_method
from dgm_edit.utils import image_to_latent, latent_to_image

from .conftest import tiny_controlnet


def test_parse_method():
    spec = parse_method("directinversion+p2p+controlnet-pose")
    assert (spec.inversion, spec.p2p, spec.condition) == ("directinversion", True, "pose")
    spec = parse_method("controlnet-depth")
    assert (spec.inversion, spec.p2p, spec.condition) == (None, False, "depth")
    assert parse_method("ddim+p2p").condition is None
    for bad in ("ddim", "controlnet", "ddim+p2p-pose", "controlnet-edges", "p2p+ddim"):
        with pytest.raises(ValueError):
            parse_method(bad)
    for name in DEFAULT_METHODS:
        assert parse_method(name).name == name
    assert all(parse_method(b + "-pose" if "controlnet" in b else b) for b in BASE_METHODS)


def vae_reconstruction(editor, image):
    return latent_to_image(editor.vae, image_to_latent(editor.vae, image))[0]


def test_direct_inversion_reconstructs_exactly(editor, image):
    recon, _ = editor("directinversion+p2p", image, "a cat on a couch", "a tiger on a couch",
                      blend_words=("cat", "tiger"), eq_word="tiger")
    assert np.array_equal(recon, vae_reconstruction(editor, image))


def test_ddim_reconstruction_drifts(editor, image):
    recon, _ = editor("ddim+p2p", image, "a cat on a couch", "a tiger on a couch",
                      blend_words=("cat", "tiger"), eq_word="tiger")
    assert np.abs(recon.astype(int) - vae_reconstruction(editor, image).astype(int)).mean() > 1


@pytest.mark.parametrize("method", DEFAULT_METHODS + ("ddim+p2p+controlnet-depth",))
def test_every_method_runs(editor, image, cond_image, method):
    recon, edited = editor(method, image, "a cat on a couch", "a tiger on a couch",
                           blend_words=("cat", "tiger"), eq_word="tiger", cond_image=cond_image)
    assert edited.shape == image.shape and edited.dtype == np.uint8
    if parse_method(method).inversion is None:
        assert recon is None
    else:
        assert recon.shape == image.shape


def test_controlnet_methods_need_a_map(editor, image):
    with pytest.raises(ValueError):
        editor("controlnet-pose", image, "a cat", "a tiger")


def test_generation_is_seeded(editor, cond_image):
    a = editor("controlnet-pose", None, "a cat", "a tiger", cond_image=cond_image, seed=3)[1]
    b = editor("controlnet-pose", None, "a cat", "a tiger", cond_image=cond_image, seed=3)[1]
    c = editor("controlnet-pose", None, "a cat", "a tiger", cond_image=cond_image, seed=4)[1]
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_zero_convolutions_start_as_identity(editor, image, cond_image):
    z0 = image_to_latent(editor.vae, image)
    cond = editor.text_encoder(editor.tokenizer(["a cat"]).input_ids)[0]
    plain = ddim_inversion(editor.unet, z0, cond, editor.sched)
    fresh = SpatialControl(tiny_controlnet(editor.unet), cond_image)
    trained = SpatialControl(editor.controlnet("pose"), cond_image)
    with_fresh = ddim_inversion(editor.unet, z0, cond, editor.sched, fresh)
    with_trained = ddim_inversion(editor.unet, z0, cond, editor.sched, trained)
    assert torch.allclose(plain[-1], with_fresh[-1], atol=1e-6)
    assert not torch.allclose(plain[-1], with_trained[-1], atol=1e-3)


def test_control_map_changes_the_edit(editor, image, cond_image):
    other = np.zeros_like(cond_image)
    a = editor("ddim+controlnet-depth", image, "a cat", "a tiger", cond_image=cond_image)[1]
    b = editor("ddim+controlnet-depth", image, "a cat", "a tiger", cond_image=other)[1]
    assert not np.array_equal(a, b)
