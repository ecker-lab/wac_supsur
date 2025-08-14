import torch

from torch import nn


class Bias3DLayer(nn.Module):
    def __init__(self, channels, initial=0, **kwargs):
        super(Bias3DLayer, self).__init__(**kwargs)

        self.bias = torch.nn.Parameter(
            torch.empty((1, channels, 1, 1, 1)).fill_(initial)
        )

    def forward(self, x):
        return x + self.bias


class Scale3DLayer(nn.Module):
    def __init__(self, channels, initial=1, **kwargs):
        super(Scale3DLayer, self).__init__(**kwargs)

        self.scale = torch.nn.Parameter(
            torch.empty((1, channels, 1, 1, 1)).fill_(initial)
        )

    def forward(self, x):
        return x * self.scale


class ChannelWiseLayerNorm(nn.Module):
    def __init__(self, channels, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.layer_norm = torch.nn.LayerNorm(channels)

    def forward(self, x):
        if len(x.shape) == 5:
            x = x.permute(0, 2, 3, 4, 1)
            x = self.layer_norm(x)
            x = x.permute(0, 4, 1, 2, 3)
        else:
            raise ValueError(f'x has {len(x.shape)} dimensions instead of 5: (batch, ch, t, w, h)')
        return x
