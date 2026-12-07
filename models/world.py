"""Vision encoder, memory cores (slot / no-memory / full-context) and the JEPA predictor.

All cores share one interface:
    core(frames (B,T,H,W,3) uint8, prev_actions (B,T) long, ts (B,n) long)
      -> mem (B, n, M, D) memory tokens at the requested steps
         [full-context also returns a key mask, since its memory grows with t]
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

N_ACT_TOKENS = 7  # 6 actions + noop


def block(d, heads, n):
    layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True,
                                       activation="gelu")
    return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)


class PatchEncoder(nn.Module):
    """64x64 frame -> 64 tokens (8x8 patches). Learned 2D position, no temporal position."""

    def __init__(self, d=256, depth=6, heads=4, patch=8, img=64):
        super().__init__()
        self.patch = patch
        self.n = (img // patch) ** 2
        self.proj = nn.Linear(3 * patch * patch, d)
        self.pos = nn.Parameter(torch.randn(1, self.n, d) * 0.02)
        self.tf = block(d, heads, depth)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):  # x: (N,H,W,3) uint8
        x = x.float().div(255.0).sub(0.5)
        N, H, W, C = x.shape
        p = self.patch
        x = x.view(N, H // p, p, W // p, p, C).permute(0, 1, 3, 2, 4, 5).reshape(N, self.n, p * p * C)
        return self.norm(self.tf(self.proj(x) + self.pos))


def encode_frames(enc, frames, ckpt=True, chunk=20):
    """Encoder is not recurrent: run it over all frames in parallel, checkpointed in chunks."""
    B, T = frames.shape[:2]
    outs = []
    for c in range(0, T, chunk):
        f = frames[:, c:c + chunk].flatten(0, 1)
        o = checkpoint(enc, f, use_reentrant=False) if ckpt and torch.is_grad_enabled() else enc(f)
        outs.append(o.view(B, -1, *o.shape[1:]))
    return torch.cat(outs, 1)  # (B,T,64,D)


class CompetitiveWrite(nn.Module):
    """Slot-Attention-style read: softmax over SLOTS (slots compete for each input token),
    then a weighted mean over tokens per slot. Plain cross-attention (softmax over tokens)
    lets every slot read the same thing, which collapsed all 64 slots to one vector."""

    def __init__(self, d):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d)
        self.scale = d ** -0.5

    def forward(self, slots, ctx):
        logits = torch.einsum("bkd,bnd->bkn", self.q(slots), self.k(ctx)) * self.scale
        attn = logits.float().softmax(dim=1) + 1e-6           # compete across slots
        attn = attn / attn.sum(dim=-1, keepdim=True)            # weighted mean over tokens
        return self.o(torch.einsum("bkn,bnd->bkd", attn.to(ctx.dtype), self.v(ctx)))


class SlotCore(nn.Module):
    """K latent slots, recurrent with a BOUNDED state.

    Per step:  h = SelfAttn(LN(s) + slot_id)          (slots talk to each other; read-only)
               u = CompetitiveWrite(LN(h), frame tokens + patch position, action)
               s = GRU(u + W h, s)                     (state is always a GRU output -> bounded)
    The frame is discarded after the write. Earlier version fed the self-attention residual
    straight back into the state: |s| grew 15 -> 1277 over 60 steps, a shared component swamped
    everything slot-specific and every slot collapsed to the same vector."""

    def __init__(self, encoder: PatchEncoder, d=256, k=64, heads=4, self_layers=2):
        super().__init__()
        self.enc, self.k, self.d = encoder, k, d
        self.init = nn.Parameter(torch.randn(1, k, d))
        self.slot_id = nn.Parameter(torch.randn(1, k, d))
        self.act = nn.Embedding(N_ACT_TOKENS, d)
        # position of each context token (64 patches + action) -> slots can specialise by where
        self.ctx_pos = nn.Parameter(torch.randn(1, encoder.n + 1, d) * 0.5)
        self.ln_s, self.ln_h, self.ln_x = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.selfattn = block(d, heads, self_layers)
        self.xattn = CompetitiveWrite(d)
        self.mix = nn.Linear(d, d)
        self.gru = nn.GRUCell(d, d)

    def initial(self, B):
        return torch.tanh(self.init).expand(B, -1, -1).float()

    def step(self, s, tok, a):
        B = s.shape[0]
        h = self.selfattn(self.ln_s(s) + self.slot_id)
        ctx = self.ln_x(torch.cat([tok, self.act(a)[:, None]], 1)) + self.ctx_pos
        u = self.xattn(self.ln_h(h), ctx) + self.mix(h)
        with torch.autocast("cuda", enabled=False):
            s = self.gru(u.float().reshape(-1, self.d), s.float().reshape(-1, self.d))
        return s.view(B, self.k, self.d)

    def forward(self, frames, prev_a, ts, ckpt=True):
        B, T = frames.shape[:2]
        tok = encode_frames(self.enc, frames, ckpt)
        s = self.initial(B)
        need = torch.zeros(T, dtype=torch.bool)
        need[ts.flatten().cpu()] = True
        out = {}
        for t in range(T):
            if ckpt and torch.is_grad_enabled():
                s = checkpoint(self.step, s, tok[:, t], prev_a[:, t], use_reentrant=False)
            else:
                s = self.step(s, tok[:, t], prev_a[:, t])
            if need[t]:
                out[t] = s
        mem = torch.stack([torch.stack([out[int(t)][b] for t in ts[b]]) for b in range(B)])
        return mem, None  # (B,n,K,D)

    @torch.no_grad()
    def rollout(self, frames, prev_a):
        """All slot states (B,T,K,D), for probes/eval."""
        B, T = frames.shape[:2]
        tok = encode_frames(self.enc, frames, ckpt=False, chunk=50)
        s = self.initial(B)
        outs = []
        for t in range(T):
            s = self.step(s, tok[:, t], prev_a[:, t])
            outs.append(s)
        return torch.stack(outs, 1)


class NoMemoryCore(nn.Module):
    """Baseline 1: memory = current frame tokens + previous action. Sets the floor."""

    def __init__(self, encoder: PatchEncoder, d=256):
        super().__init__()
        self.enc = encoder
        self.act = nn.Embedding(N_ACT_TOKENS, d)

    def forward(self, frames, prev_a, ts, ckpt=True):
        B, n = ts.shape
        bi = torch.arange(B, device=ts.device)[:, None].expand(B, n)
        f = frames[bi, ts].flatten(0, 1)
        a = prev_a[bi, ts].flatten(0, 1)
        tok = checkpoint(self.enc, f, use_reentrant=False) if ckpt and torch.is_grad_enabled() else self.enc(f)
        mem = torch.cat([tok, self.act(a)[:, None]], 1)
        return mem.view(B, n, *mem.shape[1:]), None

    @torch.no_grad()
    def rollout(self, frames, prev_a):
        B, T = frames.shape[:2]
        ts = torch.arange(T, device=frames.device)[None].expand(B, T)
        outs = [self.forward(frames[:, c:c + 50], prev_a[:, c:c + 50], ts[:, :min(50, T - c)], ckpt=False)[0]
                for c in range(0, T, 50)]
        return torch.cat(outs, 1)


class FullContextCore(nn.Module):
    """Baseline 2: causal transformer over ALL past frames (P pooled tokens/frame + action).
    The predictor attends to every token up to t: memory grows linearly with episode length."""

    def __init__(self, encoder: PatchEncoder, d=256, pool=8, heads=4, layers=4, max_t=4096):
        super().__init__()
        self.enc, self.pool, self.d = encoder, pool, d
        self.q = nn.Parameter(torch.randn(1, pool, d) * 0.02)
        self.pool_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.act = nn.Embedding(N_ACT_TOKENS, d)
        self.time = nn.Embedding(max_t, d)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, batch_first=True,
                                                                norm_first=True, activation="gelu")
                                     for _ in range(layers)])
        self.norm = nn.LayerNorm(d)

    def _frame_tokens(self, f, a):
        tok = self.enc(f)
        p, _ = self.pool_attn(self.q.expand(len(f), -1, -1), tok, tok, need_weights=False)
        return torch.cat([p, self.act(a)[:, None]], 1)  # (N, P+1, D)

    def encode_all(self, frames, prev_a, ckpt=True):
        B, T = frames.shape[:2]
        P1 = self.pool + 1
        chunks = []
        for c in range(0, T, 25):
            f, a = frames[:, c:c + 25].flatten(0, 1), prev_a[:, c:c + 25].flatten(0, 1)
            if ckpt and torch.is_grad_enabled():
                chunks.append(checkpoint(self._frame_tokens, f, a, use_reentrant=False).view(B, -1, P1, self.d))
            else:
                chunks.append(self._frame_tokens(f, a).view(B, -1, P1, self.d))
        x = torch.cat(chunks, 1) + self.time(torch.arange(T, device=frames.device))[None, :, None]
        x = x.flatten(1, 2)  # (B, T*P1, D)
        fid = torch.arange(T, device=frames.device).repeat_interleave(P1)
        mask = fid[None, :] > fid[:, None]  # True = blocked (future frame)
        for layer in self.layers:
            x = checkpoint(layer, x, mask, use_reentrant=False) if ckpt and torch.is_grad_enabled() \
                else layer(x, src_mask=mask)
        return self.norm(x), fid

    def forward(self, frames, prev_a, ts, ckpt=True):
        x, fid = self.encode_all(frames, prev_a, ckpt)
        B, n = ts.shape
        mem = x[:, None].expand(B, n, *x.shape[1:])  # (B,n,L,D) view, no copy
        key_block = fid[None, None, :] > ts[..., None]  # (B,n,L) True = not yet seen
        return mem, key_block


class Predictor(nn.Module):
    """Gated residual JEPA predictor (cf. Ren et al., content-geometry tradeoff).

    Queries start from the CURRENT frame's online tokens (one per patch position) plus a
    horizon embedding; they attend to memory tokens + the action sequence a_t..a_{t+k-1}.
        pred = skip(cur_tok) + gate * delta
    The skip path makes "copy the current view" free, so memory/actions only have to
    explain what changes (turning, out-of-view content). Horizon id 0 = recall start view."""

    def __init__(self, d=256, n_tok=64, heads=4, layers=3, max_k=64, n_horizons=16, out_dim=None):
        super().__init__()
        out_dim = out_dim or d
        self.q = nn.Parameter(torch.randn(1, n_tok, d) * 0.02)
        self.h = nn.Embedding(n_horizons, d)
        self.cur_in = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.skip = nn.Linear(d, d)
        nn.init.eye_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)
        self.gate = nn.Parameter(torch.full((out_dim,), 0.1))
        self.act = nn.Embedding(N_ACT_TOKENS, d)
        self.astep = nn.Parameter(torch.randn(1, max_k, d) * 0.02)
        self.layers = nn.ModuleList([nn.TransformerDecoderLayer(d, heads, 4 * d, 0.0, batch_first=True,
                                                                norm_first=True, activation="gelu")
                                     for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, out_dim))

    def forward(self, mem, horizon_id, actions, mem_block=None, cur_tok=None, cur_copy=None):
        """mem (N,M,D); horizon_id (N,); actions (N,k) long (k may be 0); mem_block (N,M) bool;
        cur_tok (N,64,D) online tokens of the current frame (None = no residual path);
        cur_copy (N,64,out) the current frame in target space, if given it is the copy path."""
        N = mem.shape[0]
        k = actions.shape[1]
        ctx, blk = mem, mem_block
        if k:
            at = self.act(actions) + self.astep[:, :k]
            ctx = torch.cat([mem, at], 1)
            if blk is not None:
                blk = torch.cat([blk, torch.zeros(N, k, dtype=torch.bool, device=blk.device)], 1)
        x = self.q.expand(N, -1, -1) + self.h(horizon_id)[:, None]
        if cur_tok is not None:
            x = x + self.cur_in(cur_tok)
        for layer in self.layers:
            x = layer(x, ctx, memory_key_padding_mask=blk)
        delta = self.out(x)
        if cur_copy is not None:
            return cur_copy + self.gate * delta
        if cur_tok is None:
            return delta
        return self.skip(cur_tok) + self.gate * delta


class WorldModel(nn.Module):
    def __init__(self, kind="slot", d=256, enc_depth=6, k_slots=64, horizons=(1, 2, 4, 8, 16), target="pixels"):
        super().__init__()
        self.kind, self.target = kind, target
        self.horizons = list(horizons)
        enc = PatchEncoder(d, enc_depth)
        self.core = {"slot": lambda: SlotCore(enc, d, k_slots),
                     "nomem": lambda: NoMemoryCore(enc, d),
                     "full": lambda: FullContextCore(enc, d)}[kind]()
        self.target_enc = PatchEncoder(d, enc_depth)
        self.target_enc.load_state_dict(enc.state_dict())
        for p in self.target_enc.parameters():
            p.requires_grad_(False)
        self.pred = Predictor(d, max_k=max(64, max(horizons)), n_horizons=len(horizons) + 1,
                              out_dim=PIX_DIM.get(target, d))

    @torch.no_grad()
    def ema_update(self, m):
        for pt, po in zip(self.target_enc.parameters(), self.core.enc.parameters()):
            pt.lerp_(po, 1 - m)

    @torch.no_grad()
    def targets(self, frames, center=False):
        if self.target in PIX_DIM:
            return pixel_targets(frames, pool=4 if self.target == "pixels" else 1)
        return self.latent_targets(frames, center)

    @torch.no_grad()
    def latent_targets(self, frames, center=False):
        """Target-encoder tokens for all frames: (B,T,64,D).

        Layer-normed, then centred per episode (subtract each episode's mean token at each
        patch position, rescale to unit std). Without centring, the targets are dominated by
        the episode's overall appearance (textures, lighting) and the loss barely depends on
        viewpoint or memory: measured, predicting the episode mean beat copying the current
        frame at k=16. Off by default since the gated residual predictor copies the current
        view (and so the episode's appearance) for free; centring with a whole-episode mean
        also can't be matched by a causal copy path."""
        B, T = frames.shape[:2]
        out = torch.cat([self.target_enc(frames[:, c:c + 50].flatten(0, 1)).view(B, -1, 64, self.pred.q.shape[-1])
                         for c in range(0, T, 50)], 1)
        z = F.layer_norm(out.float(), out.shape[-1:])
        if center:
            z = z - z.mean(1, keepdim=True)
            z = z / (z.std(dim=(1, 2, 3), keepdim=True) + 1e-4)
        return z


PIX_DIM = {"pixels": 12, "pixels_full": 192}  # per 8x8 patch: 2x2 pooled RGB, or full 8x8 RGB


def pixel_targets(frames, pool=4):
    """Fixed, collapse-proof targets, grouped per 8x8 patch position: (B,T,64,(8/pool)^2*3).
    pool=4 -> 16x16 image (a key is ~1 pixel); pool=1 -> full 64x64 (a key is ~16 pixels)."""
    B, T, H, W, C = frames.shape
    c = 8 // pool
    x = frames.float().div(255.0)
    x = x.view(B, T, 8, c, pool, 8, c, pool, C).mean(dim=(4, 7))       # (B,T,8,c,8,c,C)
    x = x.permute(0, 1, 2, 4, 3, 5, 6).reshape(B, T, 64, c * c * C)   # (prow,pcol) patch -> cxcxC
    return (x - 0.45) / 0.25


def cosine_ema(step, total, base=0.996, final=0.9999):
    return final - (final - base) * (math.cos(math.pi * min(step / total, 1.0)) + 1) / 2
