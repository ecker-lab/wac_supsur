import torch
from torch import nn

import numpy as np

def fourier_init(parameter, scale=0.1):
    # Get the shape of the convolutional filters
    out_channels, in_channels, t, h, w = parameter.data.shape

    # Create random frequency-domain patterns (complex)
    # Real and imaginary parts from a normal distribution
    freq_real = torch.randn(out_channels, in_channels, t, h, w)
    freq_imag = torch.randn(out_channels, in_channels, t, h, w)
    freq_complex = torch.complex(freq_real, freq_imag)

    # Perform inverse FFT to get spatial domain filters
    filters_spatial = torch.fft.ifft2(freq_complex)

    # Take the real part (imag part should be small if balanced)
    filters_spatial = filters_spatial.real * scale

    # Assign to the convolution layer’s weights
    with torch.no_grad():
        norms = filters_spatial.norm(dim=(-2, -1), keepdim=True)
        filters_spatial = filters_spatial / (norms + 1e-8)
        parameter.data = filters_spatial


class FourierInit:
    def __init__(self, scale = 1.0):
        self.scale = scale

    def init_model_weights(self, model):
        for name, parameter in model.named_parameters():
            if 'conv_spatial' in name:
                if 'bias' not in name:
                    fourier_init(parameter, scale=self.scale)
                else:
                    parameter.data = torch.zeros(parameter.shape)

class SRMInit:
    def __init__(self, scale=0.1):
        self.srm_filter = scale*np.array([
    [-1, 2, -1],
    [2, -4, 2],
    [-1, 2, -1]])


    def init_model_weights(self, model):
        for name, parameter in model.named_parameters():
            if 'conv_spatial' in name:
                if 'bias' not in name:
                    self.srm_init(parameter)
                else:
                    parameter.data = torch.zeros(parameter.shape)

    def srm_init(self, parameter):
        filter = np.tile(self.srm_filter, (parameter.shape[-1]//self.srm_filter.shape[1],
                                           parameter.shape[-2]//self.srm_filter.shape[0]))
        parameter.data = filter


class XavierInit:
    def __init__(self, gain=1., separate_features=False, freeze_bias=False):
        self.gain = gain
        self.separate_features = separate_features
        self.feeze_bias = freeze_bias

    def init_model_weights(self, model):
        for name, parameter in model.named_parameters():
            if ('conv_spatial' in name) and 'bias' not in name:
                print('xavier initializing: ', name)
                nn.init.xavier_normal_(parameter.data, gain=self.gain)
            if 'bias' in name and self.feeze_bias:
                parameter.data = torch.zeros(parameter.shape)
                parameter.requires_grad = False
            if self.separate_features:
                if '_features' in name:
                    parameter.data = torch.eye(parameter.shape[1]).unsqueeze(0).unsqueeze(2)
                    parameter.requires_grad = False



class SingleCellInit:
    def __init__(self, train_features=False):
        self.train_features = train_features

    def init_model_weights(self, model):
        for name, parameter in model.named_parameters():
            if '_features' in name:
                parameter.data = torch.eye(parameter.data.shape[1]).unsqueeze(0).unsqueeze(2)
                if not self.train_features:
                    parameter.requires_grad = False



