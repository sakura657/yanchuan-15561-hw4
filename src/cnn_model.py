"""Narrow ResNet for 32x32 images, plus GPU-side data augmentation.

The network has a 3x3 stem and four stages of two residual blocks each
(32 -> 64 -> 128 -> 256 channels, spatial size 32 -> 16 -> 8 -> 4), followed by
global average pooling and a linear classifier: about 2.8M parameters.
``stage_features`` exposes the pooled output of every stage for linear probes.
"""

import torch
import torch.nn.functional as F
from torch import nn

WIDTHS = (32, 64, 128, 256)
BLOCKS_PER_STAGE = 2
PAD = 4


class BasicBlock(nn.Module):
    """Two 3x3 conv-BN layers with an identity (or 1x1 projection) shortcut.

    Args:
        c_in: Input channels.
        c_out: Output channels.
        stride: Stride of the first convolution (2 halves the spatial size).
    """

    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = nn.Sequential()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                                          nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class NarrowResNet(nn.Module):
    """ResNet-18-style network with a quarter of the usual channel widths.

    Args:
        num_classes: Number of output classes.
        widths: Channels of the four stages.
    """

    def __init__(self, num_classes=10, widths=WIDTHS):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        stages, c_in = [], widths[0]
        for i, width in enumerate(widths):
            blocks = []
            for j in range(BLOCKS_PER_STAGE):
                blocks.append(BasicBlock(c_in, width, 2 if (j == 0 and i > 0) else 1))
                c_in = width
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)
        self.fc = nn.Linear(c_in, num_classes)

    def stage_features(self, x):
        """Globally average-pooled output of each stage.

        Args:
            x: Normalized images, shape ``(B, 3, 32, 32)``.

        Returns:
            List of four tensors of shape ``(B, width)``; the last one is the
            penultimate representation the classifier sees.
        """
        out, feats = self.stem(x), []
        for stage in self.stages:
            out = stage(out)
            feats.append(out.mean(dim=(2, 3)))
        return feats

    def forward(self, x):
        return self.fc(self.stage_features(x)[-1])


def count_parameters(model):
    """Number of trainable parameters.

    Args:
        model: A ``torch.nn.Module``.

    Returns:
        Integer count.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def augment(x, generator):
    """Random 32x32 crop from a 4-pixel zero-padded image, plus random horizontal flip.

    Runs on whatever device ``x`` lives on. The random draws come from a seeded
    CPU generator, so the augmentation sequence is reproducible.

    Args:
        x: Normalized images, shape ``(B, C, 32, 32)``.
        generator: Seeded ``torch.Generator`` (CPU).

    Returns:
        Augmented tensor of the same shape.
    """
    b, _, h, w = x.shape
    dy = torch.randint(0, 2 * PAD + 1, (b,), generator=generator).to(x.device)
    dx = torch.randint(0, 2 * PAD + 1, (b,), generator=generator).to(x.device)
    flip = (torch.rand(b, generator=generator) < 0.5).to(x.device)
    return crop_and_flip(x, dy, dx, flip)


def crop_and_flip(x, dy, dx, flip):
    """Deterministic part of ``augment``: crop at offsets (dy, dx) and flip where asked.

    Args:
        x: Images, shape ``(B, C, H, W)``.
        dy: Row offsets into the padded image, integers in ``[0, 2 * PAD]``.
        dx: Column offsets, same range.
        flip: Boolean tensor; ``True`` flips that image left-right.

    Returns:
        Tensor of shape ``(B, C, H, W)``. Offsets of ``PAD`` with no flip return ``x``.
    """
    b, _, h, w = x.shape
    padded = F.pad(x, (PAD, PAD, PAD, PAD))
    rows = dy[:, None] + torch.arange(h, device=x.device)            # (B, H)
    cols = dx[:, None] + torch.arange(w, device=x.device)            # (B, W)
    batch = torch.arange(b, device=x.device)[:, None, None]
    out = padded[batch, :, rows[:, :, None], cols[:, None, :]]       # (B, H, W, C)
    out = out.permute(0, 3, 1, 2)
    return torch.where(flip[:, None, None, None], out.flip(3), out).contiguous()
