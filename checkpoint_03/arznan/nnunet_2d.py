"""2D nnU-Net для MSD Liver, Isensee et al., таблица SN6.5."""

import torch
from torch import nn
from torch.nn import functional as F


def block(a, b, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, 1), nn.InstanceNorm2d(b, affine=True), nn.LeakyReLU(0.01, inplace=True),
        nn.Conv2d(b, b, 3, 1, 1), nn.InstanceNorm2d(b, affine=True), nn.LeakyReLU(0.01, inplace=True),
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [32, 64, 128, 256, 512, 512, 512, 512]
        self.first = block(1, channels[0])
        self.down = nn.ModuleList(block(a, b, 2) for a, b in zip(channels, channels[1:]))
        self.up = nn.ModuleList()
        self.decode = nn.ModuleList()
        self.head = nn.ModuleList()
        for a, b in zip(channels[:0:-1], channels[-2::-1]):
            self.up.append(nn.ConvTranspose2d(a, b, 2, 2, bias=False))
            self.decode.append(block(2 * b, b))
            self.head.append(nn.Conv2d(b, 3, 1, bias=False))

        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(layer.weight, a=0.01)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.first(x)
        skips, outputs = [], []
        for down in self.down:
            skips.append(x)
            x = down(x)
        for up, decode, head in zip(self.up, self.decode, self.head):
            x = decode(torch.cat((up(x), skips.pop()), dim=1))
            outputs.append(head(x))
        return outputs[::-1]


def loss(outputs, y):
    total = 0
    for i, logits in enumerate(outputs[:-1]):
        scale = 2 ** i
        target = y[:, scale // 2::scale, scale // 2::scale].contiguous()
        logits = logits.float()
        p = logits.softmax(1)[:, 1:]
        mask = torch.stack((target == 1, target == 2), dim=1).float()
        axes = (0, 2, 3)
        dice = (2 * (p * mask).sum(axes) + 1e-5) / ((p + mask).sum(axes) + 1e-5 + 1e-8)
        total = total + (F.cross_entropy(logits, target) - dice.mean()) / scale
    return total / sum(0.5 ** i for i in range(len(outputs) - 1))
