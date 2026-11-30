"""Structure-aware trajectory autoencoder and conditional latent diffusion."""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .relast import RELATIONS


@dataclass(frozen=True)
class Config:
    vocabulary: int
    max_tokens: int
    max_points: int
    width: int = 192
    latent: int = 32
    heads: int = 6
    layers: int = 8

    def serialize(self):
        return asdict(self)

    def __post_init__(self):
        if self.width < 16 or self.heads < 1 or self.width % self.heads:
            raise ValueError("width must be at least 16 and divisible by heads")
        if self.width % 2 or min(self.latent, self.layers, self.max_tokens) < 1:
            raise ValueError("width must be even, and latent, layers, and max tokens positive")
        if self.max_points < 4 or self.max_points % 4 or self.vocabulary < 3:
            raise ValueError("max points must be divisible by four and vocabulary must contain symbols")


def positions(index, dim):
    frequencies = torch.exp(
        torch.arange(dim // 2, device=index.device, dtype=torch.float32) *
        (-math.log(10_000) / (dim // 2 - 1))
    )
    phase = index.float().unsqueeze(-1) * frequencies
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


def mask_values(tensor, mask):
    return tensor * mask.unsqueeze(-1).to(tensor.dtype)


class Convolution(nn.Module):
    """Rank-two kernel storage lets the full convolution kernel use Muon."""
    def __init__(self, inputs, outputs, kernel, stride=1, padding=0, up=False):
        super().__init__()
        self.shape = (inputs, outputs, kernel) if up else (outputs, inputs, kernel)
        self.weight = nn.Parameter(torch.empty(self.shape[0], self.shape[1] * kernel))
        self.bias = nn.Parameter(torch.zeros(outputs))
        self.stride, self.padding, self.up = stride, padding, up
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x):
        weights = self.weight.view(self.shape)
        kernel = F.conv_transpose1d if self.up else F.conv1d
        return kernel(x.transpose(1, 2), weights, self.bias,
                      stride=self.stride, padding=self.padding).transpose(1, 2)


class LocalBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mix = Convolution(width, width, 3, padding=1)
        self.ff = nn.Sequential(nn.Linear(width, width * 2), nn.SiLU(),
                                nn.Linear(width * 2, width))

    def forward(self, x, mask):
        features = self.mix(mask_values(self.norm(x), mask))
        return mask_values(x + self.ff(features), mask)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, width * 2, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def split(self, tensor):
        return tensor.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, query, context, valid):
        q = self.split(self.q(query))
        k, v = (self.split(x) for x in self.kv(context).chunk(2, dim=-1))
        attended = F.scaled_dot_product_attention(q, k, v, valid[:, None, None, :])
        return self.out(attended.transpose(1, 2).flatten(2))


class MathVAE(nn.Module):
    def __init__(self, config):
        super().__init__()
        w = config.width
        self.config = config
        self.input = nn.Linear(4, w)
        self.down = nn.ModuleList(Convolution(w, w, 4, 2, 1) for _ in range(2))
        self.encoder = nn.ModuleList(LocalBlock(w) for _ in self.down)
        self.posterior = nn.Linear(w, config.latent * 2)
        self.decode_input = nn.Linear(config.latent, w)
        self.up = nn.ModuleList(Convolution(w, w, 4, 2, 1, up=True) for _ in range(2))
        self.decoder = nn.ModuleList(LocalBlock(w) for _ in self.up)
        self.trajectory = nn.Linear(w, 3)
        self.ocr_input = nn.Linear(config.latent, w)
        self.ocr_attn = Attention(w, config.heads)
        self.ocr_norm = nn.LayerNorm(w)
        self.ocr_ff = nn.Sequential(nn.Linear(w, w * 2), nn.GELU(), nn.Linear(w * 2, w))
        self.symbol = nn.Linear(w, config.vocabulary)
        self.relation = nn.Linear(w, len(RELATIONS))
        self.depth = nn.Linear(w, 49)

    def encode(self, ink):
        valid = ink[..., 3].bool()
        x = mask_values(self.input(ink), valid)
        for down, block in zip(self.down, self.encoder):
            valid = valid.unflatten(-1, (-1, 2)).any(-1)
            x = block(down(x), valid)
        mean, logvar = self.posterior(x).float().chunk(2, dim=-1)
        return mask_values(mean, valid), mask_values(logvar.clamp(-10, 4), valid), valid

    def decode(self, latent, valid):
        x = mask_values(self.decode_input(latent), valid)
        for up, block in zip(self.up, self.decoder):
            valid = valid.repeat_interleave(2, dim=-1)
            x = block(up(x), valid)
        return self.trajectory(x).float()

    def recognize(self, latent, valid, tokens):
        # Slot queries know only position, never the ground-truth symbols or relations.
        width = self.config.width
        memory = self.ocr_input(latent)
        memory = memory + positions(torch.arange(memory.size(1), device=memory.device), width)
        query = positions(torch.arange(tokens, device=memory.device), width)
        query = query.unsqueeze(0).expand(memory.size(0), -1, -1)
        features = query + self.ocr_attn(query, memory, valid)
        features = features + self.ocr_ff(self.ocr_norm(features))
        return self.symbol(features), self.relation(features), self.depth(features)

    def loss(self, ink, tree, stochastic=True, kl_weight=1e-4):
        truth, valid = ink[..., :3], ink[..., 3].bool()
        mean, logvar, zmask = self.encode(ink)
        z = mean + torch.randn_like(mean) * (logvar * 0.5).exp() if stochastic else mean
        z = mask_values(z, zmask)
        xy_pen = self.decode(z, zmask)
        coords = xy_pen[..., :2]
        coord = masked_mean(F.smooth_l1_loss(coords, truth[..., :2], reduction="none", beta=.06), valid)
        # Stroke tangents constrain individual traces while absolute coordinates preserve layout.
        same_stroke = valid[:, 1:] & ~truth[:, 1:, 2].bool()
        target_delta = truth[:, 1:, :2] - truth[:, :-1, :2]
        predicted_delta = coords[:, 1:] - coords[:, :-1]
        tangent = masked_mean(F.smooth_l1_loss(predicted_delta, target_delta,
                                               reduction="none", beta=.02), same_stroke)
        target = truth[..., 2]
        bce = F.binary_cross_entropy_with_logits(xy_pen[..., 2], target, reduction="none")
        positive_weight = torch.where(target > 0, 3.0, 1.0)
        pen = masked_mean(positive_weight * (-torch.expm1(-bce)).square() * bce, valid)
        kl = masked_mean(-0.5 * (1 + logvar - mean.square() - logvar.exp()), zmask)
        symbol, relation, depth = self.recognize(z, zmask, tree.size(1))
        known = tree[..., 0] > 1
        tokens = tree[..., 0] != 0
        sym = classification(symbol, tree[..., 0], known)
        rel = classification(relation, tree[..., 1], tokens)
        dep = classification(depth, tree[..., 2].clamp(max=48), tokens)
        total = coord + .5 * tangent + .25 * pen + kl_weight * kl + .05 * sym + .04 * rel + .01 * dep
        return total, dict(coord=coord, tangent=tangent, pen=pen, kl=kl, symbol=sym, relation=rel, depth=dep)


def masked_mean(loss, mask):
    while mask.ndim < loss.ndim:
        mask = mask.unsqueeze(-1)
    weight = mask.expand_as(loss)
    return (loss * weight).sum() / weight.sum().clamp_min(1)


def classification(logits, target, mask):
    return masked_mean(F.cross_entropy(logits.transpose(1, 2).float(), target, reduction="none"), mask)


class GraphEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        w = config.width
        self.symbol = nn.Embedding(config.vocabulary, w, padding_idx=0)
        self.relation = nn.Embedding(len(RELATIONS), w)
        self.depth = nn.Embedding(49, w)
        self.parent_projection = nn.Linear(w, w)
        self.local = LocalBlock(w)
        self.norm = nn.LayerNorm(w)
        self.attention = Attention(w, config.heads)
        self.length_head = nn.Sequential(nn.Linear(w + 1, w), nn.SiLU(), nn.Linear(w, 2))

    def forward(self, tree, counts):
        sym, rel, depth, parent = tree.unbind(-1)
        mask = sym.ne(0)
        symbols = self.symbol(sym)
        parent_symbols = F.pad(symbols, (0, 0, 1, 0)).gather(
            1, parent.unsqueeze(-1).expand_as(symbols))
        x = self.local(symbols + self.relation(rel) + self.depth(depth.clamp(max=48))
                       + self.parent_projection(parent_symbols), mask)
        x = x + positions(torch.arange(x.size(1), device=x.device), x.size(-1))
        normalized = self.norm(x)
        x = mask_values(x + self.attention(normalized, normalized, mask), mask)
        pooled = x.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        length = self.length_head(torch.cat((pooled, counts.float().log1p().unsqueeze(1)), dim=1)).float()
        location, log_scale = length.unbind(-1)
        # Train a distribution of log point counts to permit variation without overflow.
        return x, mask, location + math.log(64), log_scale.clamp(-2.5, 1)


class DiTBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.self_attn = Attention(width, heads)
        self.cross_attn = Attention(width, heads)
        self.ff = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(approximate="tanh"),
                                nn.Linear(width * 4, width))
        self.modulation = nn.Linear(width, 9 * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, valid, graph, graph_mask, condition):
        shift1, scale1, gate1, shift2, scale2, gate2, shift3, scale3, gate3 = (
            value.unsqueeze(1) for value in self.modulation(condition).chunk(9, dim=-1))
        y = self.norm(x) * (1 + scale1) + shift1
        x = x + gate1 * self.self_attn(y, y, valid)
        y = self.norm(x) * (1 + scale2) + shift2
        x = x + gate2 * self.cross_attn(y, graph, graph_mask)
        y = self.norm(x) * (1 + scale3) + shift3
        return mask_values(x + gate3 * self.ff(y), valid)


class MathDiT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        w = config.width
        self.graph = GraphEncoder(config)
        self.null_graph = nn.Parameter(torch.zeros(w))
        self.input = nn.Linear(config.latent, w)
        self.condition = nn.Sequential(nn.Linear(w + 1, w), nn.SiLU(), nn.Linear(w, w))
        self.blocks = nn.ModuleList(DiTBlock(w, config.heads) for _ in range(config.layers))
        self.norm = nn.LayerNorm(w, elementwise_affine=False)
        self.output = nn.Linear(w, config.latent)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def denoise(self, noisy, valid, time, counts, graph, graph_mask):
        w = self.config.width
        condition = self.condition(torch.cat(
            (positions(time * 1000, w), counts.float().log1p().unsqueeze(1)), dim=1))
        x = self.input(noisy) + positions(torch.arange(noisy.size(1), device=noisy.device), w)
        x = mask_values(x, valid)
        for block in self.blocks:
            x = block(x, valid, graph, graph_mask, condition)
        return mask_values(self.output(self.norm(x)).float(), valid)

    def drop_condition(self, graph, graph_mask, counts, drop):
        null = self.null_graph.to(graph.dtype).view(1, 1, -1)
        first = torch.arange(graph.size(1), device=graph.device).eq(0)
        graph = torch.where(drop[:, None, None], null, graph)
        graph_mask = torch.where(drop[:, None], first, graph_mask)
        return graph, graph_mask, counts.masked_fill(drop, 0)

    def loss(self, clean, valid, tree, counts, point_counts, generator=None):
        graph, graph_mask, location, log_scale = self.graph(tree, counts)
        if self.training:
            drop = torch.rand(counts.shape, device=counts.device, generator=generator) < .1
            graph, graph_mask, counts = self.drop_condition(graph, graph_mask, counts, drop)
        time = torch.randint(1, 1001, (clean.size(0),), device=clean.device,
                             generator=generator).float() / 1000
        noise = torch.randn(clean.shape, device=clean.device, generator=generator)
        signal, noise_weight = noise_schedule(time)
        xt = signal * clean + noise_weight * noise
        predicted = self.denoise(xt, valid, time, counts, graph, graph_mask)
        diffusion = masked_mean((predicted - clean).square(), valid)
        log_length = point_counts.float().log()
        length = (.5 * ((log_length - location) * (-log_scale).exp()).square() + log_scale).mean()
        return diffusion + .05 * length, dict(diffusion=diffusion, length_nll=length)


def noise_schedule(time):
    angle = time[:, None, None] * (math.pi / 2)
    return angle.cos().clamp_min(0), angle.sin()


@torch.inference_mode()
def generate(dit, vae, tree, count, stats, steps, seed, point_count=None, guidance=3.0):
    device = tree.device
    rng = torch.Generator(device=device).manual_seed(seed)
    graph, graph_mask, location, log_scale = dit.graph(tree, count)
    if guidance != 1:
        uncond = dit.drop_condition(graph, graph_mask, count, torch.ones_like(count, dtype=torch.bool))
    if point_count is None:
        noise = torch.randn((), generator=rng, device=device)
        log_length = (location + noise * log_scale.exp() * .6).clamp(
            0, math.log(dit.config.max_points))
        point_count = max(1, min(dit.config.max_points, round(log_length.exp().item())))
    length = (point_count + 3) // 4
    latent = torch.randn((1, length, dit.config.latent), generator=rng, device=device)
    valid = torch.ones((1, length), device=device, dtype=torch.bool)
    schedule = torch.linspace(1, 0, steps + 1, device=device)
    for t, next_t in zip(schedule[:-1], schedule[1:]):
        time = t.unsqueeze(0)
        estimate = dit.denoise(latent, valid, time, count, graph, graph_mask)
        if guidance != 1:
            empty_graph, empty_mask, empty_count = uncond
            unconditioned = dit.denoise(latent, valid, time, empty_count, empty_graph, empty_mask)
            estimate = unconditioned + guidance * (estimate - unconditioned)
        signal, noise = noise_schedule(time)
        eps = (latent - signal * estimate) / noise.clamp_min(1e-5)
        next_signal, next_noise = noise_schedule(next_t.unsqueeze(0))
        latent = next_signal * estimate + next_noise * eps
    mean, std = (tensor.to(device) for tensor in stats)
    result = vae.decode(latent * std + mean, valid)[0, :point_count]
    return torch.cat((result[:, :2], result[:, 2:].sigmoid()), dim=1)
