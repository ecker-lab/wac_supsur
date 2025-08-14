import os

import torch
import numpy as np
import yaml


from torch import nn

from datasets.naturalmovie_marmoset_loader import get_dataloader_dims
from models.ln_model import ParametrizedELU, multi_softplus

from models.readouts import (
    initialize_full_gaussian_readout,
    initialize_multiple_full_gaussian_readouts,
)
from utils.global_functions import (
    set_random_seed,
    model_seed,
    global_config, PROJECT_DIR,
)

from models.cores import Factorized3dCore


class Encoder(nn.Module):
    def __init__(self, core, readout, readout_nonlinearity, elu_xshift, elu_yshift, l1, n_neurons_dict,
                 init_weights=None, split_feature_training=False, ch_split=2,
                 sample_grid=None, ):
        """
            Initializes the neural network model.

            Args:
                core: The core network for feature extraction.
                readout: The readout layer for mapping features to predictions.
                readout_nonlinearity (str): Nonlinearity applied to the readout layer.
                    Supported options: "adaptive_elu", "multi_softplus".
                elu_xshift (float): Horizontal shift for ELU nonlinearity.
                elu_yshift (float): Vertical shift for ELU nonlinearity.
                l1 (float): L1 regularization coefficient.
                n_neurons_dict (dict): Dictionary mapping data keys to the number of neurons.
                init_weights (optional): Object to initialize model weights.
                                         Defaults to None resulting in random initialization.
                split_feature_training (bool): If True, splits feature vector in readout for partial training.
                ch_split (int): 1/ch is the ratio of channels that will be trained from the beginning, the rest
                 starts with requires_grad=False and can be turned on later.
                 Only used if split_feature_training is True. Cannot be None in that case. Defaults to None.
        """
        super().__init__()
        self.core = core
        self.readout = readout
        self.sample_grid = sample_grid
        self.l1 = l1
        if readout_nonlinearity == "adaptive_elu":
            self.nonlinearity = core.nonlinearities[readout_nonlinearity](
                elu_xshift, elu_yshift
            )
        elif readout_nonlinearity == 'multi_softplus':
            self.nonlinearity = core.nonlinearities[readout_nonlinearity](n_neurons_dict, data_keys = n_neurons_dict.keys())
        else:
            self.nonlinearity = core.nonlinearities[readout_nonlinearity]()
        self.visualization_dir = None

        if init_weights is not None:
            init_weights.init_model_weights(self)
            self.init_weights = init_weights

        if split_feature_training:
                assert ch_split is not None
                if readout.data_keys is not None:
                    orig_features = {}
                    later_features = {}
                    for data_key in readout.data_keys:
                        _, ch, _, _ = self.readout._modules[data_key]._features.shape
                        orig_features[data_key] = torch.nn.Parameter(self.readout._modules[data_key]._features.data[:, :ch//ch_split, :, :].clone(), requires_grad=True)
                        later_features[data_key] = torch.nn.Parameter(torch.zeros(self.readout._modules[data_key]._features.data[:, ch//ch_split:, :, :].shape), requires_grad=False)

                        del self.readout._modules[data_key]._features

                    self.orig_features = nn.ParameterDict(orig_features)
                    self.later_features = nn.ParameterDict(later_features)
                else:
                    _, ch, _, _ = self.readout._modules._features.shape
                    self.orig_features = torch.nn.Parameter(self.readout._modules._features.data[:, :ch//ch_split, :, :].clone(), requires_grad=True)
                    self.later_features = torch.nn.Parameter(self.readout._modules._features.data[:, ch//ch_split:, :, :].clone(), requires_grad=False)
                    del self.readout._modules._features
                    # self.readout._modules._features = torch.nn.Parameter(torch.cat([self.orig_features, self.later_features],
                    #                                           dim=0))

    def forward(self, x, data_key=None):
        out_core = self.core(x)
        out_core = torch.transpose(out_core, 1, 2)
        out_core = out_core.reshape(((-1,) + out_core.size()[2:]))
        if data_key is None:
            if hasattr(self, 'orig_features'):
                self.readout._modules._features = torch.cat(
            [self.orig_features, self.later_features], dim=1)
            readout_out = self.readout(out_core, sample=self.sample_grid)
        else:
            if hasattr(self, 'orig_features'):
                self.readout._modules[data_key]._features = torch.cat(
                [self.orig_features[data_key], self.later_features[data_key]], dim=1)
            readout_out = self.readout[data_key](out_core, sample=self.sample_grid)

        if isinstance(self.nonlinearity, multi_softplus):
            out = self.nonlinearity(readout_out, data_key=data_key)
        else:
            out = self.nonlinearity(readout_out)

        return out

    @staticmethod
    def build_trained(dataloaders, model_dir, model_name, data_dir, device="cpu",
                      filename='best_model.m', seed=None, dataloader_dims=None, nm=False):
        # get parameters from config file
        if '/' not in model_name:
            with open(f"{model_dir}/{model_name}/config/seed_{seed}/config.yaml", "r") as config_file:
                config = yaml.unsafe_load(config_file)
        else:
            model_name_abbrev = model_name.split('/')[0]
            with open(f"{model_dir}/{model_name_abbrev}/config/seed_{seed}/config.yaml", "r") as config_file:
                config = yaml.unsafe_load(config_file)

        model_config = config["model_config"]
        if 'split_feature_training' in model_config.keys():
            model_config['reinitialize'] = False
        else:
            model_config['reinitialize'] = True

        config['size'] = (1, 80, 90)
        config['img_h'] = 150
        config['img_w'] = 200
        if "config" not in model_config.keys():
            model_config["config"] = global_config
        if 'freeze_first_layer' not in model_config.keys():
            model_config['freeze_first_layer'] = False
        if "spatial_dilation" not in model_config.keys():
            model_config["spatial_dilation"] = 1
            model_config["temporal_dilation"] = 1
        if "hidden_spatial_dilation" not in model_config.keys():
            model_config["hidden_spatial_dilation"] = 1
            model_config["hidden_temporal_dilation"] = 1
        data_config = config["dataloader_config"]
        if dataloader_dims is None:
            n_neurons_dict, in_shapes_dict, input_channels = get_dataloader_dims(
            dataloaders
        )
        else:
            n_neurons_dict, in_shapes_dict, input_channels = dataloader_dims
        if nm:
            model_config['flip_sta'] = True
        del config["model_config"]
        del config["dataloader_config"]

        config_dict = {
            **model_config,
            **data_config,
            **config,
            "base_path": data_dir,
            "initialize_source_grid": True,
            "n_neurons_dict": n_neurons_dict,
            "in_shapes_dict": in_shapes_dict,
            "input_channels": input_channels[0],
            "model_dir": model_dir,
            "model_name": model_name,
        }
        return config_dict

    def get_max_corr(self):
        correlation = np.load(
            os.path.join(
                PROJECT_DIR,
                self.config_dict["model_dir"],
                self.config_dict["model_name"],
                "stats",
                "correlations.npy",
            )
        )
        best_epoch = np.argmax(correlation)
        max_corr = max(correlation)
        return best_epoch, max_corr

    def regularizer(self, data_key=None):
        if data_key is None:
            return self.core.regularizer() + (
                self.l1 * self.readout.feature_l1(average=False),
            )
        else:
            return self.core.regularizer() + (
                self.l1 * self.readout[data_key].feature_l1(average=False),
            )  # +l1*torch.norm(self.readout.spatial, 1) + l1*torch.norm(self.readout.features, 1)

    def freeze_first_layer(self):
        for name, parameter in self.core.named_parameters():
            print('Freezing first layer')
            if 'layer0.conv_spatial' in name:
                parameter.requires_grad = False


class FactorizedEncoder(Encoder):
    def __init__(
        self, config_dict: dict, dataloaders: dict, seed: None, trained: bool
    ) -> None:
        config_dict["padding"] = 0
        core_dict = dict(
            input_channels=config_dict["input_channels"],
            hidden_channels=config_dict["hidden_channels"],
            groups=config_dict['groups'] if 'groups' in config_dict.keys() else 1,
            spatial_input_kernel=config_dict["spatial_input_kern"],
            spatial_hidden_kernel=config_dict["spatial_hidden_kern"],
            temporal_input_kernel=config_dict["temporal_input_kern"],
            temporal_hidden_kernel=config_dict["temporal_hidden_kern"],
            stride=config_dict["stride"],
            layers=config_dict["layers"],
            gamma_input_spatial=config_dict["gamma_input"],
            gamma_input_temporal=config_dict["gamma_temporal"],
            spatial_dilation=config_dict["spatial_dilation"],
            temporal_dilation=config_dict["temporal_dilation"],
            hidden_spatial_dilation=config_dict["hidden_spatial_dilation"],
            hidden_temporal_dilation=config_dict["hidden_temporal_dilation"],
            bias=config_dict["bias"],
            hidden_nonlinearities=config_dict["core_nonlinearity"],
            x_shift=config_dict["elu_xshift"],
            y_shift=config_dict["elu_yshift"],
            batch_norm=config_dict["batch_norm"],
            laplace_padding=config_dict["laplace_padding"],
            input_regularizer=config_dict["input_regularizer"],
            padding=config_dict["padding"],
            final_nonlin=config_dict["final_nonlinearity"],
            independent_bn_bias=config_dict["independent_bn_bias"],
            freeze_first_layer=config_dict["freeze_first_layer"]
        )

        readout_dict = dict(
            retina_index=config_dict["retina_index"],
            data_dir=config_dict["base_path"],
            oracle_correlation_threshold=config_dict["oracle_correlation_threshold"],
            explainable_variance_threshold=config_dict[
                "explainable_variance_threshold"
            ],
            readout_bias=config_dict["readout_bias"],
            in_shapes_dict=config_dict["in_shapes_dict"],
            n_neurons_dict=config_dict["n_neurons_dict"],
            init_mu_range=config_dict["init_mu_range"],
            init_sigma=config_dict["init_sigma"],
            use_grid_mean_predictor=config_dict["use_grid_mean_predictor"],
            initialize_source_grid=config_dict["initialize_source_grid"],
            dataloaders=dataloaders,
            readout_type=config_dict["readout_type"],
            config=config_dict["config"],
            img_h=config_dict["img_h"],
            img_w=config_dict["img_w"],
            subsample=config_dict["subsample"],
            flip_sta=config_dict["flip_sta"] if 'flip_sta' in config_dict.keys() else False,
            cell_index=config_dict["cell_index"],
            recalculate_source_grid = config_dict['recalculate_source_grid'] if 'recalculate_source_grid' in config_dict.keys() else True,


        )
        print(f'flipping sta {readout_dict["flip_sta"]}')
        core = Factorized3dCore(**core_dict)
        self.config_dict = config_dict
        if seed is None:
            self.seed = model_seed
        else:
            self.seed = seed
        self.trained = trained
        readout = initialize_full_gaussian_readout(core=core, **readout_dict)
        super().__init__(
            core,
            readout,
            config_dict["readout_nonlinearity"],
            config_dict["elu_xshift"],
            config_dict["elu_yshift"],
            config_dict["l1"],
            config_dict['n_neurons_dict'],
            init_weights=config_dict['initial_weights'],
            ch_split=config_dict['ch_split']
        )

    @staticmethod
    def build_trained(
        dataloaders, model_dir, model_name, data_dir, seed=None, device="cpu",
            filename='best_model.m', dataloader_dims=None, nm=False
    ):
        # get parameters from config file
        config_dict = Encoder.build_trained(
            dataloaders=dataloaders,
            model_dir=model_dir,
            model_name=model_name,
            device=device,
            data_dir=data_dir,
            dataloader_dims=dataloader_dims,
            nm=nm
        )
        model = FactorizedEncoder(
            config_dict=config_dict, dataloaders=dataloaders, seed=seed, trained=True,
        )
        print(seed)
        state_dict = torch.load(
            f"{model_dir}/{model_name}/weights/seed_{model.seed}/{filename}",
            map_location=torch.device(device),
        )["model"]

        model.load_state_dict(state_dict)
        model.config_dict = config_dict
        model.to(device)
        return model

    @staticmethod
    def build_initial(dataloaders, config_dict, device='cuda', seed=None):
        n_neurons_dict, in_shapes_dict, input_channels = get_dataloader_dims(
            dataloaders
        )

        config_dict = {
            **config_dict,
            "n_neurons_dict": n_neurons_dict,
            "in_shapes_dict": in_shapes_dict,
            "input_channels": input_channels[0],
        }
        set_random_seed(seed)
        model = FactorizedEncoder(
            config_dict=config_dict, dataloaders=dataloaders, seed=seed, trained=False
        )
        model.config_dict = config_dict
        model.to(device)
        return model


class MultiRetinalFactorizedEncoder(Encoder):
    def __init__(
        self, config_dict: dict, dataloaders: dict, seed: None, trained: bool,
    ) -> None:
        config_dict["padding"] = 0
        core_dict = dict(
            input_channels=config_dict["input_channels"],
            hidden_channels=config_dict["hidden_channels"],
            spatial_input_kernel=config_dict["spatial_input_kern"],
            spatial_hidden_kernel=config_dict["spatial_hidden_kern"],
            temporal_input_kernel=config_dict["temporal_input_kern"],
            temporal_hidden_kernel=config_dict["temporal_hidden_kern"],
            groups=config_dict['groups'] if 'groups' in config_dict.keys() else 1,
            stride=config_dict["stride"],
            layers=config_dict["layers"],
            gamma_input_spatial=config_dict["gamma_input"],
            gamma_input_temporal=config_dict["gamma_temporal"],
            spatial_dilation=config_dict["spatial_dilation"],
            temporal_dilation=config_dict["temporal_dilation"],
            hidden_spatial_dilation=config_dict["hidden_spatial_dilation"],
            hidden_temporal_dilation=config_dict["hidden_temporal_dilation"],
            bias=config_dict["bias"],
            hidden_nonlinearities=config_dict["core_nonlinearity"],
            x_shift=config_dict["elu_xshift"],
            y_shift=config_dict["elu_yshift"],
            batch_norm=config_dict["batch_norm"],
            laplace_padding=config_dict["laplace_padding"],
            input_regularizer=config_dict["input_regularizer"],
            padding=config_dict["padding"],
            final_nonlin=config_dict["final_nonlinearity"],
            independent_bn_bias=config_dict["independent_bn_bias"],
            freeze_first_layer=config_dict['freeze_first_layer'] if 'freeze_first_layer' in config_dict.keys() else False
        )

        data_keys = config_dict["in_shapes_dict"].keys()
        readout_dict = dict(
            data_keys=data_keys,

            data_dir=config_dict["base_path"],
            oracle_correlation_threshold=config_dict["oracle_correlation_threshold"],
            explainable_variance_threshold=config_dict[
                "explainable_variance_threshold"
            ],
            readout_bias=config_dict["readout_bias"],
            in_shapes_dict=config_dict["in_shapes_dict"],
            n_neurons_dict=config_dict["n_neurons_dict"],
            init_mu_range=config_dict["init_mu_range"],
            init_sigma=config_dict["init_sigma"],
            use_grid_mean_predictor=config_dict["use_grid_mean_predictor"],
            initialize_source_grid=config_dict["initialize_source_grid"],
            dataloaders=dataloaders,
            readout_type=config_dict["readout_type"],
            config=config_dict["config"],
            img_h=config_dict["img_h"],
            img_w=config_dict["img_w"],
            subsample=config_dict["subsample"],
            flip_sta=config_dict['flip_sta'] if 'flip_sta' in config_dict.keys() else False,
            readout_init=config_dict['readout_init'] if 'readout_init' in config_dict.keys() else False,
            gt_source_grid=config_dict['gt_source_grid'] if 'gt_source_grid' in config_dict.keys() else None,
            recalculate_source_grid=config_dict[
                'recalculate_source_grid'] if 'recalculate_source_grid' in config_dict.keys() else True

        )

        core = Factorized3dCore(**core_dict)
        self.config_dict = config_dict
        if seed is None:
            self.seed = model_seed
        else:
            self.seed = seed
        self.trained = trained

        readout = initialize_multiple_full_gaussian_readouts(**readout_dict, core=core)

        super().__init__(
            core,
            readout,
            config_dict["readout_nonlinearity"],
            config_dict["elu_xshift"],
            config_dict["elu_yshift"],
            config_dict["l1"],
            config_dict['n_neurons_dict'],
            init_weights = config_dict['initial_weights'] if 'initial_weights' in config_dict.keys() else None,
            split_feature_training = config_dict['split_feature_training'] if 'split_feature_training' in config_dict.keys() else None,
            ch_split=config_dict['ch_split'] if 'ch_split' in config_dict.keys() else None,
            sample_grid = config_dict['sample_grid'] if 'sample_grid' in config_dict.keys() else None,

        )



    @staticmethod
    def build_trained(
        dataloaders, model_dir, model_name, data_dir, seed=None, device="cpu",
            filename='best_model.m', dataloader_dims=None, nm=False
    ):
        # get parameters from config file
        config_dict = Encoder.build_trained(
            dataloaders=dataloaders,
            model_dir=model_dir,
            model_name=model_name,
            device=device,
            data_dir=data_dir,
            seed=seed,
            dataloader_dims=dataloader_dims,
            nm=nm
        )
        model = MultiRetinalFactorizedEncoder(
            config_dict=config_dict, dataloaders=dataloaders, seed=seed, trained=True
        )
        print(seed)
        print(model_dir)
        print(model_name)
        state_dict = torch.load(
            f"{model_dir}/{model_name}/weights/seed_{model.seed}/{filename}",
            map_location=torch.device(device), weights_only=False
        )["model"]
        if '/' in model_name:
            if 'pn_1' in model_name:
                for l_index, feature in enumerate(model.core.features):
                    print(feature)
                    if hasattr(feature, 'nonlin'):
                        if l_index == 0:
                            model.core.features.layer0.nonlin = ParametrizedELU()
                        elif l_index == 1:
                            model.core.features.layer1.nonlin = ParametrizedELU()
                        elif l_index == 2:
                            model.core.features.layer2.nonlin = ParametrizedELU()
                        elif l_index == 3:
                            model.core.features.layer3.nonlin = ParametrizedELU()
        model.load_state_dict(state_dict)
        model.config_dict = config_dict
        model.to(device)
        return model

    @staticmethod
    def build_initial(dataloaders, config_dict, device='cuda', seed=None):
        n_neurons_dict, in_shapes_dict, input_channels = get_dataloader_dims(
            dataloaders
        )

        config_dict = {
            **config_dict,
            "n_neurons_dict": n_neurons_dict,
            "in_shapes_dict": in_shapes_dict,
            "input_channels": input_channels[0],
        }
        set_random_seed(seed)
        model = MultiRetinalFactorizedEncoder(
            config_dict=config_dict, dataloaders=dataloaders, seed=seed, trained=False
        )
        model.config_dict = config_dict
        model.to(device)
        return model