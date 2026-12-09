"""Inference for the NomosUni SPAN checkpoint with pre-fused convolutions."""

# Adapted from hongyuanyu/SPAN (c77a5917759f09e66fbc7124220c5afc5ee221e5),
# basicsr/archs/span_arch.py. Copyright 2018-2022 BasicSR Authors.
# Apache-2.0. See installer/Apache-2.0.txt.

import torch
from torch import nn
from torch.nn import functional as F


def _convolution(weight, bias):
    outputs, inputs, size, _ = weight.shape
    conv = nn.Conv2d(inputs, outputs, size, padding=size // 2)
    conv.weight = nn.Parameter(weight, requires_grad=False)
    conv.bias = nn.Parameter(bias, requires_grad=False)
    return conv


def _fused_conv(state, prefix):
    # Compose the 1×1, 3×3 and 1×1 convolutions, then add the 1×1 shortcut.
    layers = f'{prefix}.conv'
    input_projection = state[f'{layers}.0.weight'][:, :, 0, 0]
    spatial = state[f'{layers}.1.weight']
    output_projection = state[f'{layers}.2.weight'][:, :, 0, 0]
    projected = torch.einsum('abxy,bi->aixy', spatial, input_projection)
    weight = torch.einsum('oa,aixy->oixy', output_projection, projected)
    weight[:, :, 1, 1] += state[f'{prefix}.sk.weight'][:, :, 0, 0]
    bias = spatial.sum(dim=(2, 3)) @ state[f'{layers}.0.bias'] + state[f'{layers}.1.bias']
    bias = output_projection @ bias + state[f'{layers}.2.bias'] + state[f'{prefix}.sk.bias']
    return _convolution(weight, bias)


class _AttentionBlock(nn.Module):
    def __init__(self, state, prefix):
        super().__init__()
        self.first = _fused_conv(state, f'{prefix}.c1_r')
        self.second = _fused_conv(state, f'{prefix}.c2_r')
        self.third = _fused_conv(state, f'{prefix}.c3_r')

    def forward(self, image):
        first = F.silu(self.first(image))
        second = F.silu(self.second(first))
        third = self.third(second)
        return (third + image) * (torch.sigmoid(third) - 0.5), first


class NomosUniSPAN(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.register_buffer('mean', torch.tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1))
        self.head = _fused_conv(state, 'conv_1')
        self.first_block = _AttentionBlock(state, 'block_1')
        self.remaining_blocks = nn.ModuleList(_AttentionBlock(state, f'block_{i}') for i in range(2, 7))
        self.tail = _fused_conv(state, 'conv_2')
        self.merge = _convolution(state['conv_cat.weight'], state['conv_cat.bias'])
        self.reconstruct = _convolution(state['upsampler.0.weight'], state['upsampler.0.bias'])

    def forward(self, image):
        features = self.head((image - self.mean) * 255.0)
        first, _ = self.first_block(features)
        residual = first
        for block in self.remaining_blocks:
            residual, last_inner = block(residual)
        merged = self.merge(torch.cat((features, self.tail(residual), first, last_inner), dim=1))
        return F.pixel_shuffle(self.reconstruct(merged), 2)
