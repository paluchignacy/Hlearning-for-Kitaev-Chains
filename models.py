"""Enkodery: mapa prądu I(V1, V2) -> parametry Hamiltonianu theta = (delta, t, U_ij).

Na wzór Encoder_simpleCNN / Encoder_ViT z Hlearning/utils_nn.py, dostosowane do:
  - wejścia (B, 1, H, W): jedna mapa prądu zamiast 16 map przewodnictwa,
  - wyjścia (B, n_params): 4 / 9 / 14 parametrów dla N = 2 / 3 / 4,
  - rozmiaru modelu ustawianego parametrem (oś złożoności modelu).

Użycie:
    lo, hi, names = param_ranges(N=2)
    enc = build_encoder('cnn_m', lo, hi)
    theta_hat = enc(maps)            # (B, 4)
"""
import torch
import torch.nn as nn

import qd_common


def param_ranges(N, scale=1.0):
    """(lo, hi, names) jako tensory; zakresy z qd_common (te same co w generatorze)."""
    lo, hi = qd_common.param_ranges(N, scale)
    f32 = dict(dtype=torch.float32)
    return torch.tensor(lo, **f32), torch.tensor(hi, **f32), qd_common.param_names(N)


class BoundedHead(nn.Module):
    """Sigmoid przeskalowany do [lo, hi] z marginesem (jak scale/offset w Hlearning, tam 10%)."""

    def __init__(self, in_features, lo, hi, margin=0.1):
        super().__init__()
        self.linear = nn.Linear(in_features, len(lo))
        span = hi - lo
        self.register_buffer('scale', span * (1 + 2 * margin))
        self.register_buffer('offset', lo - span * margin)

    def forward(self, x):
        return torch.sigmoid(self.linear(x)) * self.scale + self.offset


class CNNEncoder(nn.Module):
    """depth bloków [conv-BN-ReLU-conv-BN-ReLU-maxpool], kanały width * 2^i."""

    def __init__(self, lo, hi, width=16, depth=3, in_channels=1, margin=0.1):
        super().__init__()
        layers, c_in = [], in_channels
        for i in range(depth):
            c_out = width * 2 ** i
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                       nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                       nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = BoundedHead(c_in, lo, hi, margin)

    def forward(self, x):
        return self.head(self.features(x))


class ResNetEncoder(nn.Module):
    """ResNet z torchvision (bez wag pretrained), 1 kanał wejściowy."""

    def __init__(self, lo, hi, arch='resnet18', in_channels=1, margin=0.1):
        super().__init__()
        import torchvision
        net = getattr(torchvision.models, arch)(weights=None)
        net.conv1 = nn.Conv2d(in_channels, 64, 3, 1, 1, bias=False)  # małe mapy: bez stride 2
        net.maxpool = nn.Identity()
        n_feat = net.fc.in_features
        net.fc = nn.Identity()
        self.features = net
        self.head = BoundedHead(n_feat, lo, hi, margin)

    def forward(self, x):
        return self.head(self.features(x))


class ViTEncoder(nn.Module):
    """Vision Transformer z timm, trenowany od zera na mapach (1, img_size, img_size)."""

    def __init__(self, lo, hi, img_size=64, patch=8, dim=192, depth=6, heads=3, in_channels=1, margin=0.1):
        super().__init__()
        from timm.models.vision_transformer import VisionTransformer
        self.features = VisionTransformer(img_size=img_size, patch_size=patch, in_chans=in_channels,
                                          embed_dim=dim, depth=depth, num_heads=heads, num_classes=0)
        self.head = BoundedHead(dim, lo, hi, margin)

    def forward(self, x):
        return self.head(self.features(x))


# Presety rozmiaru: oś "złożoność modelu".
PRESETS = {
    'cnn_s':    (CNNEncoder, dict(width=8, depth=3)),
    'cnn_m':    (CNNEncoder, dict(width=16, depth=4)),
    'cnn_l':    (CNNEncoder, dict(width=32, depth=5)),
    'resnet18': (ResNetEncoder, dict(arch='resnet18')),
    'resnet34': (ResNetEncoder, dict(arch='resnet34')),
    'vit_t':    (ViTEncoder, dict(dim=96, depth=4, heads=3)),
    'vit_s':    (ViTEncoder, dict(dim=192, depth=6, heads=3)),
    'vit_m':    (ViTEncoder, dict(dim=384, depth=8, heads=6)),
}


def build_encoder(name, lo, hi, img_size=64, **overrides):
    cls, kw = PRESETS[name]
    kw = {**kw, **overrides}
    if cls is ViTEncoder:
        kw.setdefault('img_size', img_size)
    return cls(lo, hi, **kw)


def n_weights(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    for N in (2, 3, 4):
        lo, hi, names = param_ranges(N)
        print(f'N={N}: {len(names)} parametrów: {", ".join(names)}')
    lo, hi, _ = param_ranges(2)
    x = torch.randn(4, 1, 64, 64)
    for name in PRESETS:
        try:
            enc = build_encoder(name, lo, hi)
        except ImportError as e:
            print(f'{name:9s} pominięty ({e})')
            continue
        y = enc(x)
        ok = bool(((y >= lo - .1 * (hi - lo)) & (y <= hi + .1 * (hi - lo))).all())
        print(f'{name:9s} wagi={n_weights(enc):>11,d}  wyjście={tuple(y.shape)}  w zakresie={ok}')
