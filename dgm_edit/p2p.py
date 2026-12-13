import numpy as np
import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import AttnProcessor2_0

MAX_TOKENS = 77
SELF_ATTN_MAX_TOKENS = 32 * 32
BLEND_RESOLUTION = 16


def word_token_indices(prompt, word, tokenizer):
    words = prompt.split(" ")
    places = [i for i, w in enumerate(words) if w == word]
    if not places:
        return []
    pieces = [tokenizer.decode([tok]).strip("#") for tok in tokenizer.encode(prompt)][1:-1]
    out, cur_len, ptr = [], 0, 0
    for i, piece in enumerate(pieces):
        if ptr >= len(words):
            break
        cur_len += len(piece)
        if ptr in places and i + 1 < MAX_TOKENS:
            out.append(i + 1)
        if cur_len >= len(words[ptr]):
            ptr += 1
            cur_len = 0
    return out


def align_tokens(src_prompt, tgt_prompt, tokenizer, max_len=MAX_TOKENS):
    x, y = tokenizer.encode(src_prompt), tokenizer.encode(tgt_prompt)
    nx, ny = len(x), len(y)
    gap, match, mismatch = 0, 1, -1
    left_move, up_move, diag_move = 1, 2, 3

    score = np.zeros((nx + 1, ny + 1))
    move = np.zeros((nx + 1, ny + 1), dtype=np.int64)
    score[0, 1:] = np.arange(1, ny + 1) * gap
    score[1:, 0] = np.arange(1, nx + 1) * gap
    move[0, 1:] = left_move
    move[1:, 0] = up_move
    for i in range(1, nx + 1):
        for j in range(1, ny + 1):
            left = score[i, j - 1] + gap
            up = score[i - 1, j] + gap
            diag = score[i - 1, j - 1] + (match if x[i - 1] == y[j - 1] else mismatch)
            best = max(left, up, diag)
            score[i, j] = best
            move[i, j] = left_move if best == left else (up_move if best == up else diag_move)

    src_of_tgt = [-1] * ny
    i, j = nx, ny
    while i > 0 or j > 0:
        if move[i, j] == diag_move:
            i, j = i - 1, j - 1
            src_of_tgt[j] = i
        elif move[i, j] == left_move:
            j -= 1
            src_of_tgt[j] = -1
        elif move[i, j] == up_move:
            i -= 1
        else:
            break

    mapper = torch.arange(max_len)
    alphas = torch.ones(max_len)
    for j, s in enumerate(src_of_tgt[:max_len]):
        mapper[j] = max(s, 0)
        alphas[j] = float(s >= 0)
    return mapper, alphas


class P2PController:
    def __init__(self, src_prompt, tgt_prompt, tokenizer, num_steps=50,
                 cross_replace=0.4, self_replace=0.6,
                 blend_words=None, eq_word=None, eq_value=2.0,
                 blend_start=0.2, blend_threshold=0.3, device="cuda"):
        self.cross_steps = int(cross_replace * num_steps)
        self.self_steps = int(self_replace * num_steps)

        mapper, alphas = align_tokens(src_prompt, tgt_prompt, tokenizer)
        self.mapper = mapper.to(device)
        self.alphas = alphas.to(device)

        self.equalizer = torch.ones(MAX_TOKENS, device=device)
        if eq_word is not None:
            self.equalizer[word_token_indices(tgt_prompt, eq_word, tokenizer)] = eq_value

        self.blend_words = None
        if blend_words is not None:
            w = torch.zeros(2, MAX_TOKENS)
            for row, (prompt, word) in enumerate(zip([src_prompt, tgt_prompt], blend_words)):
                w[row, word_token_indices(prompt, word, tokenizer)] = 1.0
            self.blend_words = w.to(device)
        self.blend_start = int(blend_start * num_steps)
        self.blend_threshold = blend_threshold

        self.num_layers = 0
        self.reset()

    def reset(self):
        self.cur_step = 0
        self.cur_layer = 0
        self.step_maps = []
        self.blend_maps = None
        self.num_callbacks = 0

    def __call__(self, attn, is_cross, place):
        if is_cross or (self.cur_step < self.self_steps and attn.shape[1] <= SELF_ATTN_MAX_TOKENS):
            half = attn.shape[0] // 2
            attn[half:] = self.edit(attn[half:], is_cross)
        self.cur_layer += 1
        if self.cur_layer == self.num_layers:
            self.cur_layer = 0
            self.cur_step += 1
            self._accumulate_maps()
        return attn

    def edit(self, attn, is_cross):
        heads = attn.shape[0] // 2
        attn = attn.reshape(2, heads, *attn.shape[1:])
        src, tgt = attn[0], attn[1]
        if is_cross:
            if self.cur_step < self.cross_steps:
                alphas = self.alphas.to(src.dtype)
                tgt = src[:, :, self.mapper] * alphas + tgt * (1 - alphas)
                tgt = tgt * self.equalizer.to(src.dtype)
            if self.blend_words is not None and src.shape[1] == BLEND_RESOLUTION ** 2:
                self.step_maps.append(torch.stack([src, tgt]))
        else:
            tgt = src
        return torch.stack([src, tgt]).reshape(2 * heads, *attn.shape[2:])

    def _accumulate_maps(self):
        if not self.step_maps:
            return
        maps = torch.cat(self.step_maps, dim=1)
        self.blend_maps = maps if self.blend_maps is None else self.blend_maps + maps
        self.step_maps = []

    def blend_mask(self, size):
        maps = self.blend_maps.reshape(2, -1, BLEND_RESOLUTION, BLEND_RESOLUTION, MAX_TOKENS)
        weights = self.blend_words.to(maps.dtype)[:, None, None, None, :]
        m = (maps * weights).sum(-1).mean(1, keepdim=True)
        m = F.max_pool2d(m, kernel_size=3, stride=1, padding=1)
        m = F.interpolate(m, size=size)
        m = m / m.amax(dim=(2, 3), keepdim=True).clamp_min(1e-12)
        m = m > self.blend_threshold
        return m[:1] | m[1:]

    def step_callback(self, z):
        if self.blend_words is None or self.blend_maps is None:
            return z
        self.num_callbacks += 1
        if self.num_callbacks <= self.blend_start:
            return z
        mask = self.blend_mask(z.shape[-2:]).to(z.dtype)
        z_src = z[:1]
        z_tgt = z_src + mask * (z[1:] - z_src)
        return torch.cat([z_src, z_tgt])


class P2PAttnProcessor:
    def __init__(self, controller, place):
        self.controller = controller
        self.place = place

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None, *args, **kwargs):
        is_cross = encoder_hidden_states is not None
        context = encoder_hidden_states if is_cross else hidden_states

        q = attn.head_to_batch_dim(attn.to_q(hidden_states))
        k = attn.head_to_batch_dim(attn.to_k(context))
        v = attn.head_to_batch_dim(attn.to_v(context))

        probs = attn.get_attention_scores(q, k, None)
        probs = self.controller(probs, is_cross, self.place)

        out = attn.batch_to_head_dim(torch.bmm(probs, v))
        out = attn.to_out[0](out)
        return attn.to_out[1](out)


def register_attention(unet, controller):
    if controller is None:
        unet.set_attn_processor(AttnProcessor2_0())
        return
    procs = {}
    for name in unet.attn_processors.keys():
        place = "down" if name.startswith("down") else ("mid" if name.startswith("mid") else "up")
        procs[name] = P2PAttnProcessor(controller, place)
    controller.num_layers = len(procs)
    unet.set_attn_processor(procs)
