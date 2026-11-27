"""SeamSeg network modules with the upstream parameter names (state dicts load strictly).

Derived from Mapillary Research SeamSeg (BSD-3-Clause); see THIRD_PARTY_NOTICES.md.

Traced from ``seamseg/models/resnet.py``, ``seamseg/modules/{residual,fpn}.py``
and ``seamseg/modules/heads/{rpn,fpn}.py`` at the pinned upstream revision.
Only the evaluation forward pass is implemented.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn

from .abn import ABN


def _abn(channels: int, activation: str = "leaky_relu") -> ABN:
    return ABN(channels, activation=activation, activation_param=0.01)


class ResidualBlock(nn.Module):
    """Bottleneck block: 1x1 -> 3x3 (stride) -> 1x1, projection shortcut when the shape changes."""

    def __init__(self, in_channels: int, channels: tuple[int, int, int], stride: int = 1) -> None:
        super().__init__()
        self.convs = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(in_channels, channels[0], 1, bias=False)),
            ("bn1", _abn(channels[0])),
            ("conv2", nn.Conv2d(channels[0], channels[1], 3, stride=stride, padding=1, bias=False)),
            ("bn2", _abn(channels[1])),
            ("conv3", nn.Conv2d(channels[1], channels[2], 1, bias=False)),
            ("bn3", _abn(channels[2], "identity")),
        ]))
        if stride != 1 or in_channels != channels[2]:
            self.proj_conv = nn.Conv2d(in_channels, channels[2], 1, stride=stride, bias=False)
            self.proj_bn = _abn(channels[2], "identity")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.proj_bn(self.proj_conv(x)) if hasattr(self, "proj_conv") else x
        return F.leaky_relu(self.convs(x) + residual, negative_slope=0.01)


class ResNet50(nn.Module):
    STRUCTURE = (3, 4, 6, 3)

    def __init__(self) -> None:
        super().__init__()
        self.mod1 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)),
            ("bn1", _abn(64)),
            ("pool1", nn.MaxPool2d(3, stride=2, padding=1)),
        ]))
        in_channels, channels = 64, (64, 64, 256)
        for mod_id, count in enumerate(self.STRUCTURE):
            blocks = []
            for block_id in range(count):
                stride = 2 if block_id == 0 and mod_id > 0 else 1
                blocks.append((f"block{block_id + 1}", ResidualBlock(in_channels, channels, stride)))
                in_channels = channels[2]
            self.add_module(f"mod{mod_id + 2}", nn.Sequential(OrderedDict(blocks)))
            channels = tuple(c * 2 for c in channels)

    def forward(self, x: torch.Tensor) -> "OrderedDict[str, torch.Tensor]":
        outs: OrderedDict[str, torch.Tensor] = OrderedDict()
        outs["mod1"] = self.mod1(x)
        outs["mod2"] = self.mod2(outs["mod1"])
        outs["mod3"] = self.mod3(outs["mod2"])
        outs["mod4"] = self.mod4(outs["mod3"])
        outs["mod5"] = self.mod5(outs["mod4"])
        return outs


class FPN(nn.Module):
    def __init__(self, in_channels: tuple[int, ...], out_channels: int = 256, extra_scales: int = 2) -> None:
        super().__init__()
        self.lateral = nn.ModuleList([
            nn.Sequential(OrderedDict([("conv", nn.Conv2d(c, out_channels, 1, bias=False)), ("bn", _abn(out_channels))]))
            for c in in_channels
        ])
        self.output = nn.ModuleList([
            nn.Sequential(OrderedDict([("conv", nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)), ("bn", _abn(out_channels))]))
            for _ in in_channels
        ])
        if extra_scales > 0:
            self.extra = nn.ModuleList([
                nn.Sequential(OrderedDict([
                    ("conv", nn.Conv2d(in_channels[-1] if i == 0 else out_channels, out_channels, 3, stride=2, padding=1, bias=False)),
                    ("bn", _abn(out_channels)),
                ]))
                for i in range(extra_scales)
            ])

    def forward(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        ys: list[torch.Tensor] = []
        for x_i, lateral_i in zip(xs[::-1], list(self.lateral)[::-1]):
            x_i = lateral_i(x_i)
            if ys:
                x_i = x_i + F.interpolate(ys[0], size=x_i.shape[-2:], mode="nearest")
            ys.insert(0, x_i)
        ys = [output_i(y_i) for y_i, output_i in zip(ys, self.output)]
        if hasattr(self, "extra"):
            y = xs[-1]
            for extra_i in self.extra:
                y = extra_i(y)
                ys.append(y)
        return ys


class FPNBody(nn.Module):
    def __init__(self, backbone: nn.Module, fpn: nn.Module, fpn_inputs: tuple[str, ...]) -> None:
        super().__init__()
        self.backbone = backbone
        self.fpn = fpn
        self.fpn_inputs = fpn_inputs

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outs = self.backbone(x)
        return self.fpn([outs[name] for name in self.fpn_inputs])


class RPNHead(nn.Module):
    def __init__(self, in_channels: int, num_anchors: int, hidden_channels: int = 256) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 3, padding=1, bias=False)
        self.bn1 = _abn(hidden_channels)
        self.conv_obj = nn.Conv2d(hidden_channels, num_anchors, 1)
        self.conv_bbx = nn.Conv2d(hidden_channels, num_anchors * 4, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.bn1(self.conv1(x))
        return self.conv_obj(x), self.conv_bbx(x)


class FPNMaskHead(nn.Module):
    def __init__(self, in_channels: int, num_thing: int, roi_size: tuple[int, int], fc_hidden: int = 1024, conv_hidden: int = 256) -> None:
        super().__init__()
        self.fc = nn.Sequential(OrderedDict([
            ("fc1", nn.Linear(int(roi_size[0] * roi_size[1] * in_channels / 4), fc_hidden, bias=False)),
            ("bn1", _abn(fc_hidden)),
            ("fc2", nn.Linear(fc_hidden, fc_hidden, bias=False)),
            ("bn2", _abn(fc_hidden)),
        ]))
        self.roi_cls = nn.Linear(fc_hidden, num_thing + 1)
        self.roi_bbx = nn.Linear(fc_hidden, num_thing * 4)
        self.conv = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(in_channels, conv_hidden, 3, padding=1, bias=False)), ("bn1", _abn(conv_hidden)),
            ("conv2", nn.Conv2d(conv_hidden, conv_hidden, 3, padding=1, bias=False)), ("bn2", _abn(conv_hidden)),
            ("conv3", nn.Conv2d(conv_hidden, conv_hidden, 3, padding=1, bias=False)), ("bn3", _abn(conv_hidden)),
            ("conv4", nn.Conv2d(conv_hidden, conv_hidden, 3, padding=1, bias=False)), ("bn4", _abn(conv_hidden)),
            ("conv_up", nn.ConvTranspose2d(conv_hidden, conv_hidden, 2, stride=2, bias=False)), ("bn_up", _abn(conv_hidden)),
        ]))
        self.roi_msk = nn.Conv2d(conv_hidden, num_thing, 1)

    def forward(self, x: torch.Tensor, do_cls_bbx: bool = True, do_msk: bool = True):
        cls_logits = bbx_logits = msk_logits = None
        if do_cls_bbx:
            x_fc = F.avg_pool2d(x, 2)
            x_fc = self.fc(x_fc.reshape(x_fc.size(0), -1))
            cls_logits = self.roi_cls(x_fc)
            bbx_logits = self.roi_bbx(x_fc).view(x_fc.size(0), -1, 4)
        if do_msk:
            msk_logits = self.roi_msk(self.conv(x))
        return cls_logits, bbx_logits, msk_logits


class _MiniDL(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dilation: int, pooling_size: tuple[int, int]) -> None:
        super().__init__()
        self.pooling_size = pooling_size
        self.conv1_3x3 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.conv1_dil = nn.Conv2d(in_channels, out_channels, 3, dilation=dilation, padding=dilation, bias=False)
        self.conv1_glb = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn1 = _abn(out_channels * 3)
        self.conv2 = nn.Conv2d(out_channels * 3, out_channels, 1, bias=False)
        self.bn2 = _abn(out_channels)

    def _global_pooling(self, x: torch.Tensor) -> torch.Tensor:
        pooling_size = (min(self.pooling_size[0], x.shape[2]), min(self.pooling_size[1], x.shape[3]))
        padding = (
            (pooling_size[1] - 1) // 2,
            (pooling_size[1] - 1) // 2 if pooling_size[1] % 2 == 1 else (pooling_size[1] - 1) // 2 + 1,
            (pooling_size[0] - 1) // 2,
            (pooling_size[0] - 1) // 2 if pooling_size[0] % 2 == 1 else (pooling_size[0] - 1) // 2 + 1,
        )
        pool = F.avg_pool2d(x, pooling_size, stride=1)
        return F.pad(pool, pad=padding, mode="replicate")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.conv1_3x3(x), self.conv1_dil(x), self.conv1_glb(self._global_pooling(x))], dim=1)
        return self.bn2(self.conv2(self.bn1(x)))


class FPNSemanticHeadDeeplab(nn.Module):
    def __init__(self, in_channels: int, min_level: int, levels: int, num_classes: int, hidden_channels: int = 128,
                 dilation: int = 6, pooling_size: tuple[int, int] = (64, 64)) -> None:
        super().__init__()
        self.min_level = min_level
        self.levels = levels
        self.output = nn.ModuleList([_MiniDL(in_channels, hidden_channels, dilation, pooling_size) for _ in range(levels)])
        self.conv_sem = nn.Conv2d(hidden_channels * levels, num_classes, 1)

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        xs = list(xs[self.min_level:self.min_level + self.levels])
        ref_size = xs[0].shape[-2:]
        for i, output in enumerate(self.output):
            xs[i] = output(xs[i])
            if i > 0:
                xs[i] = F.interpolate(xs[i], size=ref_size, mode="bilinear", align_corners=False)
        return self.conv_sem(torch.cat(xs, dim=1))


class PanopticNet(nn.Module):
    """Container whose sub-module names (``body``, ``rpn_head``, ``roi_head``, ``sem_head``) match the snapshot."""

    def __init__(self, *, num_stuff: int, num_thing: int, fpn_out_channels: int, extra_scales: int,
                 num_anchors: int, roi_size: tuple[int, int], sem_min_level: int, sem_levels: int, sem_pooling_size: tuple[int, int]) -> None:
        super().__init__()
        backbone = ResNet50()
        fpn = FPN((256, 512, 1024, 2048), fpn_out_channels, extra_scales)
        self.body = FPNBody(backbone, fpn, ("mod2", "mod3", "mod4", "mod5"))
        self.rpn_head = RPNHead(fpn_out_channels, num_anchors)
        self.roi_head = FPNMaskHead(fpn_out_channels, num_thing, roi_size)
        self.sem_head = FPNSemanticHeadDeeplab(fpn_out_channels, sem_min_level, sem_levels, num_stuff + num_thing, pooling_size=sem_pooling_size)
