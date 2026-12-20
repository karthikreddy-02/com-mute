"""Independent implementation of the causal small OVC system (table 1, d2)."""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F


def scan(gate, candidate):
    """Equation 1 with a zero initial state. Inputs have shape [batch, time, channels]."""
    if gate.device.type == 'mps' and gate.dtype == torch.float32:
        return MetalScan.apply(gate.contiguous(), candidate.contiguous())
    # Prefix composition of affine maps. Pair adjacent time steps recursively.
    def prefix(a, b):
        if a.size(1) == 1:
            return b
        even = a.size(1) // 2 * 2
        right = a[:, 1::2]
        odd_states = prefix(right * a[:, :even:2], right * b[:, :even:2] + b[:, 1::2])
        previous = F.pad(odd_states[:, : (a.size(1) - 1) // 2], (0, 0, 1, 0))
        even_states = a[:, ::2] * previous + b[:, ::2]
        pairs = torch.stack((even_states[:, :even // 2], odd_states), 2).flatten(1, 2)
        return torch.cat((pairs, even_states[:, even // 2:]), dim=1)
    return prefix(1 - gate, gate * candidate)


@lru_cache(maxsize=1)
def metal():
    # Assign one independent recurrence to each thread. No cumulative divisions.
    return torch.mps.compile_shader("""
    kernel void forward_scan(device float* out, constant uint& T, constant uint& C,
        device const float* gate, device const float* candidate,
        uint idx [[thread_position_in_grid]]) {
        uint j = (idx / C) * T * C + idx % C;
        float h = 0;
        for (uint t=0; t<T; ++t, j+=C) {
            h += gate[j] * (candidate[j] - h);
            out[j] = h;
        }
    }
    kernel void backward_scan(device float* dg, device float* dc, constant uint& T,
        constant uint& C, device const float* gate, device const float* candidate,
        device const float* states, device const float* grad,
        uint idx [[thread_position_in_grid]]) {
        uint j = (idx / C) * T * C + (T-1)*C + idx % C;
        float dh = 0;
        for (uint t=T; t>0; --t, j-=C) {
            dh += grad[j];
            dg[j] = dh * (candidate[j] - (t>1 ? states[j-C] : 0.f));
            dc[j] = dh * gate[j];
            dh *= (1 - gate[j]);
        }
    }
    """)


class MetalScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, candidate):
        b, t, c = gate.shape
        states = torch.empty_like(gate)
        metal().forward_scan(states, t, c, gate, candidate, threads=b*c)
        ctx.save_for_backward(gate, candidate, states)
        return states

    @staticmethod
    def backward(ctx, gradient):
        gate, candidate, states = ctx.saved_tensors
        b, t, c = gate.shape
        dg, dc = torch.empty_like(gate), torch.empty_like(candidate)
        metal().backward_scan(dg, dc, t, c, gate, candidate, states, gradient.contiguous(), threads=b*c)
        return dg, dc


class Block(nn.Module):
    """Causal Mamba-MinGRU. The auxiliary path also reads the reversed recording."""
    def __init__(self, width, bidirectional=False):
        super().__init__()
        self.bidirectional = bidirectional
        self.norm = nn.LayerNorm(width)
        h = 2 * width
        # Two signals for MinGRU, one for the outer SiLU gate.
        self.expand = nn.Linear(width, 3*h)
        self.conv = nn.Conv1d(2*h, 2*h, 4, groups=2*h)
        self.project = nn.Linear(h, width)

    def forward(self, x):
        h = self.project.in_features
        y, z = self.expand(self.norm(x)).split((2*h, h), dim=-1)
        y = F.silu(self.conv(F.pad(y.transpose(1, 2), (3, 0))).transpose(1, 2))
        gate, candidate = y.chunk(2, dim=-1)
        gate = gate.sigmoid()
        out = scan(gate, candidate)
        if self.bidirectional:
            reverse = scan(gate.flip(1), candidate.flip(1)).flip(1)
            out = (out + reverse) * 0.5
        return x + self.project(out * F.silu(z))


class Enrollment(nn.Module):
    def __init__(self, width, aux):
        super().__init__()
        self.encoder = nn.Conv1d(1, 256, 32, stride=16, bias=False)
        self.net = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, aux),
                                 *(Block(aux, True) for _ in range(5)))
        self.pool = nn.Sequential(nn.LayerNorm(aux), nn.Linear(aux, width))

    def forward(self, reference):
        features = self.encoder(reference[:, None]).relu().transpose(1, 2)
        return self.pool(self.net(features).mean(1, keepdim=True))


class Cancellation(nn.Module):
    def __init__(self, width=128, aux=192):
        super().__init__()
        self.enroll = Enrollment(width, aux)
        self.encoder = nn.Conv1d(1, 256, 32, stride=16, bias=False)
        self.input_layer = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, width))
        self.blocks = nn.ModuleList(Block(width) for _ in range(15))
        self.mask = nn.Linear(width, 256)
        self.decoder = nn.ConvTranspose1d(256, 1, 32, stride=16, bias=False)

    def suppress(self, mix, embedding):
        # Pad one half-window before and after, and preserve any partial last frame.
        padded = F.pad(mix[:, None], (16, 16 + (-mix.size(1)) % 16))
        features = self.encoder(padded).relu().transpose(1, 2)
        x = self.input_layer(features)
        for i, block in enumerate(self.blocks, start=1):
            x = block(x)
            if i == 8:
                x = x * embedding
        masked = features * self.mask(x).sigmoid()
        return self.decoder(masked.transpose(1, 2))[:, 0, 16:16 + mix.size(1)]

    def forward(self, mix, reference):
        return self.suppress(mix, self.enroll(reference))


def threshold_sdr(output, wanted, mixture):
    """Equations 3–5. Clamp denominators only for numerical safety at silence."""
    def energy(x):
        return x.square().sum(-1)
    power = energy(wanted)
    active = energy(output - wanted) / power.clamp_min(1e-12) + 1e-3
    silent = energy(output) + 1e-2 * energy(mixture)
    return 10 * torch.where(power > 0, active, silent).clamp_min(1e-12).log10().mean()
