from collections import OrderedDict
from neuralpredictors import regularizers
from neuralpredictors.layers.cores import Core
from training.regularizers import TimeLaplaceL23d
import torch
from torch import nn
from neuralpredictors.layers.activations import AdaptiveELU
import math
from models.norms import Bias3DLayer, Scale3DLayer, ChannelWiseLayerNorm
from models.ln_model import parametrized_softplus, multi_softplus


class Core3d(Core):
    def initialize(self, cuda=False):
        self.apply(self.init_conv)
        self.put_to_cuda(cuda=cuda)

    def put_to_cuda(self, cuda):
        if cuda:
            self.cuda()

    @staticmethod
    def init_conv(m):
        if isinstance(m, nn.Conv3d):
            nn.init.xavier_normal_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0)


class Factorized3dCore(nn.Module):
    def __init__(
            self,
            input_channels,
            hidden_channels,
            spatial_input_kernel,
            temporal_input_kernel,
            spatial_hidden_kernel,
            temporal_hidden_kernel,
            final_nonlin,
            layers=3,
            stride=1,
            x_shift=0.0,
            y_shift=0.0,
            gamma_input_spatial=0,
            gamma_input_temporal=0,
            hidden_nonlinearities="elu",
            bias=True,
            batch_norm=None,
            padding=False,
            batch_norm_scale=True,
            independent_bn_bias=True,
            momentum=0.01,
            laplace_padding=None,
            input_regularizer="Laplace2d",
            spatial_dilation=1,
            temporal_dilation=1,
            hidden_spatial_dilation=1,
            hidden_temporal_dilation=1,
            cuda=False,
            groups=1,
            freeze_first_layer=False
    ):
        """
        Core, similar to BasicCore but the convolution is separated into first spatial and then temporal.

        :param input_channels: integer, number of input channels as in
        :param hidden_channels: number of hidden channels (i.e feature maps) in each hidden layer
        :param spatial_input_kernel: kernel size of the first spatial layer (i.e. the input layer)
        :param temporal_input_kernel: kernel size of the temporal layer
        :param spatial_hidden_kernel:  kernel size of each hidden layer's spatial kernel
        :param temporal_hidden_kernel:  kernel size of each hidden layer's temporal kernel
        :param spatial_dilation: dilation of ONLY the first spatial kernel (both width and height)
        :param temporal dilation: dilation of ONLY the first temporal kernel
        :param final_nonlin: bool specifiyng whether to include a nonlinearity after last core convolution
        :param layers: number of layers
        :param stride: the stride of the convolutions.
        :param x_shift: shift in x axis in case ELU is the nonlinearity
        :param y_shift: shift in y axis in case ELU is the nonlinearity
        :param gamma_input_spatial: regularizer factor for spatial smoothing
        :param gamma_input_temporal: regularizer factor for temporal smoothing
        :param hidden_nonlinearities:
        :param bias: adds a bias layer - TODO: actually now does not do anything I think
        :param batch_norm: bool specifying whether to include batch norm after convolution in core
        :param padding: whether to pad convolutions. Defaults to False.
        :param batch_norm_scale: bool, if True, a scaling factor after BN will be learned.
        :param independent_bn_bias: If False, will allow for scaling the batch norm, so that batchnorm
                                    and bias can both be true. Defaults to True.
        :param momentum: momentum for batch norm
        :param laplace_padding: padding size for the laplace convolution. If padding = None, it defaults to half of
                the kernel size (recommended). Setting Padding to 0 is not recommended and leads to artefacts,
                zero is the default however to recreate backwards compatibility.
        :param input_regularizer: specifies what kind of spatial regularized is applied. Must match one of the
                                  regularizers in neuralpredictors.regularizers
        :param cuda:
        """
        super().__init__()

        regularizer_config = (
            dict(padding=laplace_padding, kernel=spatial_input_kernel)
            if input_regularizer == "GaussianLaplaceL2"
            else dict(padding=laplace_padding)
        )
        self._input_weight_regularizer = regularizers.__dict__[input_regularizer](
            **regularizer_config
        )
        self.temporal_regularizer = TimeLaplaceL23d()
        self.layers = layers
        self.input_channels = input_channels
        self.groups = groups
        self.spatial_input_kernel = spatial_input_kernel
        self.temporal_input_kernel = temporal_input_kernel
        self.hidden_channels = hidden_channels
        self.spatial_hidden_kernel = spatial_hidden_kernel
        self.temporal_hidden_kernel = temporal_hidden_kernel
        self.bias = bias
        self.stride = stride
        self.spatial_dilation = spatial_dilation
        self.temporal_dilation = temporal_dilation
        self.hidden_spatial_dilation = hidden_spatial_dilation
        self.hidden_temporal_dilation = hidden_temporal_dilation
        self.padding = padding
        self.gamma_input_spatial = gamma_input_spatial
        self.gamma_input_temporal = gamma_input_temporal
        self.nonlinearities = {
            "elu": torch.nn.ELU,
            "softplus": torch.nn.Softplus,
            "relu": torch.nn.ReLU,
            "adaptive_elu": AdaptiveELU,
            "parametrized_softplus": parametrized_softplus,
            'multi_softplus': multi_softplus
        }
        if isinstance(self.hidden_channels, str):
            self.hidden_channels = int(self.hidden_channels)

        if isinstance(self.hidden_channels, int):
            if self.layers >= 1:
                self.hidden_channels = [hidden_channels] * self.layers
            else:
                self.hidden_channels = []
        if isinstance(self.spatial_hidden_kernel, tuple):
            if self.layers > 1:
                self.spatial_hidden_kernel = [self.spatial_hidden_kernel] * (
                        self.layers - 1
                )
                self.temporal_hidden_kernel = [self.temporal_hidden_kernel] * (
                        self.layers - 1
                )
            else:
                self.spatial_hidden_kernel = []
                self.temporal_hidden_kernel = []

        if isinstance(self.stride, int):
            self.stride = [self.stride] * self.layers

        if isinstance(self.hidden_spatial_dilation, int):
            self.hidden_spatial_dilation = (self.hidden_spatial_dilation,) * (layers-1)

        if isinstance(self.hidden_temporal_dilation, int):
            self.hidden_temporal_dilation = (self.hidden_temporal_dilation,) * (layers - 1)

        if isinstance(self.groups, int):
            self.groups = (self.groups, ) * layers

        # to work with old version where it was either batch norm or nothing
        if isinstance(batch_norm, bool):
            batch_norm = ('b', ) * layers

        self.features = nn.Sequential()
        layer = OrderedDict()
        layer["conv_spatial"] = nn.Conv3d(
            in_channels=input_channels,
            out_channels=self.hidden_channels[0],
            groups=1,
            kernel_size=(1,) + self.spatial_input_kernel,
            stride=(1, self.stride[0], self.stride[0]),
            bias=self.bias,
            dilation=(1, self.spatial_dilation, self.spatial_dilation),
            padding=(
                0,
                (self.spatial_input_kernel[0]) // 2,
                (self.spatial_input_kernel[1]) // 2,
            )
            if self.padding
            else 0,
        )
        layer["conv_temporal"] = nn.Conv3d(
            self.hidden_channels[0],
            self.hidden_channels[0],
            groups=self.groups[0],
            kernel_size=(temporal_input_kernel, 1, 1),
            bias=self.bias,
            dilation=(self.temporal_dilation, 1, 1),
        )
        if (batch_norm[0] == 'b') and (final_nonlin or (layers > 1)):
            if independent_bn_bias:
                layer["norm"] = nn.BatchNorm3d(self.hidden_channels[0], momentum=momentum)
            else:
                layer["norm"] = nn.BatchNorm3d(
                    self.hidden_channels[0],
                    momentum=momentum,
                    affine=bias and batch_norm_scale,
                )
                if bias:
                    if not batch_norm_scale:
                        layer["bias"] = Bias3DLayer(self.hidden_channels[0])
                elif batch_norm_scale:
                    layer["scale"] = Scale3DLayer(self.hidden_channels[0])
        elif (batch_norm[0] == 'l') and (final_nonlin or (layers > 1)):
            layer['norm'] = ChannelWiseLayerNorm(self.hidden_channels[0])
        else:
            print('No batchnorm!')

        if (layers > 1) or final_nonlin:
            if hidden_nonlinearities == "adaptive_elu":
                layer["nonlin"] = self.nonlinearities[hidden_nonlinearities](
                    xshift=x_shift, yshift=y_shift
                )
            else:
                layer["nonlin"] = self.nonlinearities[hidden_nonlinearities]()

        self.features.add_module("layer0", nn.Sequential(layer))

        for l_index in range(0, self.layers - 1):
            layer = OrderedDict()
            layer[f"conv_spatial_{l_index + 1}"] = nn.Conv3d(
                in_channels=self.hidden_channels[l_index],
                out_channels=self.hidden_channels[l_index + 1],
                groups=self.groups[l_index+1],
                kernel_size=(1,) + (self.spatial_hidden_kernel[l_index]),
                stride=(1, self.stride[l_index], self.stride[l_index]),
                bias=self.bias,
                dilation=(
                    1,
                    self.hidden_spatial_dilation[l_index],
                    self.hidden_spatial_dilation[l_index],
                ),
                padding=(
                    0,
                    (self.spatial_hidden_kernel[l_index][0]) // 2,
                    (self.spatial_hidden_kernel[l_index][1]) // 2,
                )
                if self.padding
                else 0,
            )
            layer[f"conv_temporal_{l_index + 1}"] = nn.Conv3d(
                self.hidden_channels[l_index + 1],
                self.hidden_channels[l_index + 1],
                groups=self.groups[l_index+1],
                kernel_size=(self.temporal_hidden_kernel[l_index], 1, 1),
                bias=self.bias,
                dilation=(self.hidden_temporal_dilation[l_index], 1, 1),
            )

            if batch_norm[l_index + 1] == 'b':
                if independent_bn_bias:
                    layer["norm"] = nn.BatchNorm3d(
                        self.hidden_channels[l_index + 1], momentum=momentum
                    )
                else:
                    layer["norm"] = nn.BatchNorm3d(
                        self.hidden_channels[l_index + 1],
                        momentum=momentum,
                        affine=bias and batch_norm_scale,
                    )
                    if bias:
                        if not batch_norm_scale:
                            layer["bias"] = Bias3DLayer(self.hidden_channels[l_index + 1])
                    elif batch_norm_scale:
                        layer["scale"] = Scale3DLayer(self.hidden_channels[l_index + 1])
            elif batch_norm[l_index + 1] == 'l':
                layer['norm'] = ChannelWiseLayerNorm(hidden_channels[l_index + 1])
            if final_nonlin or (l_index < self.layers):
                if hidden_nonlinearities == "adaptive_elu":
                    layer["nonlin"] = self.nonlinearities[hidden_nonlinearities](
                        x_shift=x_shift, y_shift=y_shift
                    )
                else:
                    layer["nonlin"] = self.nonlinearities[hidden_nonlinearities]()

            self.features.add_module("layer{}".format(l_index + 1), nn.Sequential(layer))

    def forward(self, x):
        for _, features in enumerate(self.features):
            x = features(x)
        return x


    def laplace_spatial(self):
        laplace = 0
        laplace += self._input_weight_regularizer(
            self.features[0].conv_spatial.weight[:, :, 0, :, :]
        )
        return laplace

    def laplace_temporal(self):
        laplace = self.temporal_regularizer(
            self.features[0].conv_temporal.weight[:, :, :, 0, 0]
        )
        return laplace

    def regularizer(self):
        return (
            self.gamma_input_spatial * self.laplace_spatial(),
            self.gamma_input_temporal * self.laplace_temporal(),
        )

    def get_output_shape(self, input_shape, layer=None):
        if len(input_shape) == 5:
            input_shape = input_shape[1:]
        ch, t, h, w = input_shape[:]

        if layer is None:
            layers = self.layers
        else:
            layers = layer

        for i in range(layers):
            if i == 0:
                temp_kernel_size = self.temporal_input_kernel
                spatial_kernel_size = self.spatial_input_kernel
                spatial_dilation = self.spatial_dilation
                temporal_dilation = self.temporal_dilation
            else:
                temp_kernel_size = self.temporal_hidden_kernel[i - 1]
                spatial_kernel_size = self.spatial_hidden_kernel[i - 1]
                spatial_dilation = self.hidden_spatial_dilation[i - 1]
                temporal_dilation = self.hidden_temporal_dilation[i - 1]

            t = math.floor(t - (temp_kernel_size - 1) * temporal_dilation)
            h = math.floor(
                (h - (spatial_kernel_size[0] - 1) * spatial_dilation - 1)
                / self.stride[i]
                + 1
            )
            w = math.floor(
                (w - (spatial_kernel_size[1] - 1) * spatial_dilation - 1)
                / self.stride[i]
                + 1
            )

        output_shape = self.hidden_channels[layers - 1], t, h, w
        print("factorized core output shape:", output_shape)
        return output_shape

    def get_kernels(self):
        return [(self.temporal_input_kernel,) + self.spatial_input_kernel] + [
            (temporal_kernel,) + self.get_spatial_kernel_size(spatial_kernel, i)
            for i, (temporal_kernel, spatial_kernel) in enumerate(zip(
                self.temporal_hidden_kernel, self.spatial_hidden_kernel
            ))
        ]

    def get_spatial_kernel_size(self, kernel_size, layer):
        if layer == 0:
            return kernel_size
        else:
            x = (kernel_size[0] - 1) * (self.hidden_spatial_dilation[layer-1] - 1) + kernel_size[0]
            y = (kernel_size[1] - 1) * (self.hidden_spatial_dilation[layer-1] - 1) + kernel_size[1]
        return x,y


    def visualize_filters(self):
        raise NotImplementedError
