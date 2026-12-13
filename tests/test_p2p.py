import torch

from dgm_edit.p2p import P2PController, align_tokens, register_attention, word_token_indices


def test_word_swap_alignment(tokenizer):
    mapper, alphas = align_tokens("a cat on a couch", "a tiger on a couch", tokenizer)
    assert mapper[:7].tolist() == [0, 1, 0, 3, 4, 5, 6]
    assert alphas[:7].tolist() == [1, 1, 0, 1, 1, 1, 1]


def test_inserted_word_alignment(tokenizer):
    mapper, alphas = align_tokens("a cat on a couch", "a big cat on a couch", tokenizer)
    assert mapper[:8].tolist() == [0, 1, 0, 2, 3, 4, 5, 6]
    assert alphas[:8].tolist() == [1, 1, 0, 1, 1, 1, 1, 1]
    assert mapper[20].item() == 20


def test_word_token_indices(tokenizer):
    assert word_token_indices("a cat on a couch", "couch", tokenizer) == [5]
    assert word_token_indices("a cat on a couch", "dog", tokenizer) == []


def make_controller(tokenizer, steps=10):
    return P2PController("a cat on a couch", "a tiger on a couch", tokenizer, num_steps=steps,
                         blend_words=("cat", "tiger"), eq_word="tiger", device="cpu")


def test_controller_counts_layers_and_steps(pipe, tokenizer):
    controller = make_controller(tokenizer)
    register_attention(pipe.unet, controller)
    try:
        with torch.no_grad():
            for _ in range(3):
                pipe.unet(torch.randn(4, 4, 32, 32), 500, encoder_hidden_states=torch.randn(4, 77, 32))
    finally:
        register_attention(pipe.unet, None)
    assert controller.num_layers == 32
    assert controller.cur_step == 3
    assert controller.cur_layer == 0
    assert tuple(controller.blend_maps.shape) == (2, 40, 256, 77)
    assert torch.nonzero(controller.equalizer != 1).flatten().tolist() == [2]


def test_controller_never_changes_source_branch(tokenizer):
    controller = make_controller(tokenizer)
    controller.num_layers = 32
    heads = 8
    cross = torch.rand(4 * heads, 256, 77).softmax(-1)
    self_attn = torch.rand(4 * heads, 256, 256).softmax(-1)
    for attn, is_cross in ((cross, True), (self_attn, False)):
        before = attn.clone()
        after = controller(attn, is_cross, "down")
        assert torch.equal(after[: 3 * heads], before[: 3 * heads])
        assert not torch.equal(after[3 * heads:], before[3 * heads:])


def test_self_attention_injection_window(tokenizer):
    controller = make_controller(tokenizer, steps=10)
    controller.num_layers = 1
    heads = 8
    for step in range(10):
        attn = torch.rand(4 * heads, 64, 64).softmax(-1)
        out = controller(attn.clone(), False, "mid")
        injected = torch.equal(out[3 * heads:], out[2 * heads:3 * heads])
        assert injected == (step < 6)


def test_local_blend_keeps_source_outside_mask(tokenizer):
    controller = make_controller(tokenizer, steps=10)
    controller.blend_maps = torch.zeros(2, 40, 256, 77)
    controller.blend_maps[:, :, :10, 2] = 1.0
    controller.num_callbacks = controller.blend_start
    z = torch.randn(2, 4, 64, 64)
    out = controller.step_callback(z.clone())
    mask = controller.blend_mask(z.shape[-2:])[0, 0]
    assert torch.equal(out[0], z[0])
    assert torch.allclose(out[1][:, ~mask], z[0][:, ~mask], atol=1e-6)
    assert torch.allclose(out[1][:, mask], z[1][:, mask], atol=1e-6)
