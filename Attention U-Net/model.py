"""Attention U-Net (Oktay et al., 2018) for dense AGBD regression.

Encoder: depth x [conv-BN-ReLU x2 (+ optional SE) -> maxpool]; bottleneck; decoder with
transposed-conv upsampling. On every skip connection an additive attention gate uses the
upsampled decoder feature (gating signal g) to weight the encoder feature x pixel by pixel:
    alpha = sigmoid(psi(ReLU(W_g g + W_x x)));  x_hat = alpha * x
Set attention_gates=False for a plain U-Net with identical capacity otherwise (ablation).
Output: softplus (non-negative) AGBD / target_scale for every pixel.

Late fusion of context layers (e.g. climate, ctx_channels > 0): the raw context rasters are z-scored with
training statistics stored in the model, passed through a small per-pixel branch (two 1x1 convs), and
concatenated with the last decoder features just before the output layer:
    image -> encoder/decoder -> F (base_channels)      context -> 1x1 -> 1x1 -> C (ctx_hidden)
    [F, C] -> 1x1 conv + ReLU -> 1x1 head -> softplus
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SE(nn.Module):
    """Squeeze-and-excitation: learns per-channel weights (e.g. how much to trust S1 vs S2 vs DEM)."""

    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(ch, max(ch // r, 4)), nn.ReLU(inplace=True),
                                nn.Linear(max(ch // r, 4), ch), nn.Sigmoid())

    def forward(self, x):
        w = self.fc(x.mean((2, 3)))
        return x * w[:, :, None, None]


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, se=False, dropout=0.0):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                  nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        if se:
            layers.append(SE(cout))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class AttentionGate(nn.Module):
    def __init__(self, g_ch, x_ch, inter_ch):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(g_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.wx = nn.Sequential(nn.Conv2d(x_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        alpha = self.psi(F.relu(self.wg(g) + self.wx(x), inplace=True))
        return x * alpha, alpha


class AttentionUNet(nn.Module):
    def __init__(self, in_channels, base_channels=32, depth=4, attention_gates=True, se_blocks=False, dropout=0.1,
                 ctx_channels=0, ctx_hidden=16):
        super().__init__()
        ch = [base_channels * 2 ** i for i in range(depth + 1)]
        self.depth, self.use_gates = depth, attention_gates
        self.enc = nn.ModuleList([ConvBlock(in_channels if i == 0 else ch[i - 1], ch[i], se=se_blocks)
                                  for i in range(depth)])
        self.bottleneck = ConvBlock(ch[depth - 1], ch[depth], se=se_blocks, dropout=dropout)
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(depth)])
        self.gates = nn.ModuleList([AttentionGate(ch[i], ch[i], max(ch[i] // 2, 1)) if attention_gates
                                    else nn.Identity() for i in range(depth)])
        self.dec = nn.ModuleList([ConvBlock(2 * ch[i], ch[i]) for i in range(depth)])
        self.ctx_channels = int(ctx_channels)
        if self.ctx_channels:
            self.register_buffer("ctx_mean", torch.zeros(self.ctx_channels))
            self.register_buffer("ctx_std", torch.ones(self.ctx_channels))
            self.ctx_branch = nn.Sequential(nn.Conv2d(self.ctx_channels, ctx_hidden, 1), nn.ReLU(inplace=True),
                                            nn.Conv2d(ctx_hidden, ctx_hidden, 1), nn.ReLU(inplace=True))
            self.fuse = nn.Sequential(nn.Conv2d(ch[0] + ctx_hidden, ch[0], 1), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(ch[0], 1, 1)

    def set_context_stats(self, mean, std):
        """Training-fold mean/std of each context layer; kept in the checkpoint with the weights."""
        self.ctx_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.ctx_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-6))

    def forward(self, x, ctx=None, return_attention=False):
        if x.shape[-1] % 2 ** self.depth or x.shape[-2] % 2 ** self.depth:
            raise ValueError(f"Input size {tuple(x.shape[-2:])} must be divisible by {2 ** self.depth}")
        skips = []
        for blk in self.enc:
            x = blk(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        alphas = []
        for i in reversed(range(self.depth)):
            d = self.up[i](x)
            s = skips[i]
            if self.use_gates:
                s, a = self.gates[i](d, s)
                alphas.append(a)
            x = self.dec[i](torch.cat([s, d], 1))
        if self.ctx_channels:                                    # late fusion of the context layers
            if ctx is None:
                raise ValueError("this model fuses context layers (e.g. climate); pass ctx=")
            c = (ctx.float() - self.ctx_mean[None, :, None, None]) / self.ctx_std[None, :, None, None]
            c = torch.nan_to_num(c, nan=0.0).to(x.dtype)
            x = self.fuse(torch.cat([x, self.ctx_branch(c)], 1))
        out = F.softplus(self.head(x))
        return (out, alphas) if return_attention else out


def build_model(cfg, in_channels, ctx_channels=0):
    m = cfg["model"]
    ctx_hidden = int((cfg.get("context") or {}).get("branch_channels", 16))
    return AttentionUNet(in_channels, m["base_channels"], m["depth"], m["attention_gates"],
                         m["se_blocks"], m["dropout"], ctx_channels=ctx_channels, ctx_hidden=ctx_hidden)
