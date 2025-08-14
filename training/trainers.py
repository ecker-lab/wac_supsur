import os
from pathlib import Path
from datetime import date
import numpy as np
import pandas
import torch
import yaml
from neuralpredictors.training import LongCycler
from nnfabrik import builder
from torch import nn, optim
from tqdm import tqdm

import wandb
import models

from models.ln_model import FactorizedModel, Model
from training.trainer_classes import BaseTrainer
from training.measures import correlation, variance_of_predictions
from training.train_steps import train_step, save_checkpoint, model_step
from utils.global_functions import (global_config, model_seed)


def train_cnn(
        dataloader_config: dict,
        model_config: dict,
        directory_prefix: str = "basic",
        lr: float = 0.001,
        epochs: int = 15,
        gmp: int = 0,
        readout: str = "isotropic",
        regularizer_start: int = 0,
        stopper_patience: int = 15,
        scheduler_patience: int = 5,
        basepath: str = None,
        log_dir: str = "None",
        device: str = "cpu",
        dataloader_fn: str = "datasets.white_noise_loader",
        model_fn: str = "models.cnn.BasicEncoder.build_initial",
        seed: int = None,
        config: dict = None,
        wandb_log: bool = True,
        config_file: str = None,
        loss: str = 'poisson',
        learn_filter: bool = True,
        save_every_epoch: bool = False,
        trained_model: object = None,
        scheduler_type:str = 'plateau',
        optimizer_type='adam',
        wandb_run=None
) -> float:
    if config is None:
        config = global_config

    if (model_config["retina_index"] == '-1') or (model_config["retina_index"] == -1):
        model_config["retina_index"] = None
        dataloader_config["retina_index"] = None

    if isinstance(model_config["retina_index"], int):
        model_config["retina_index"] = f'0{model_config["retina_index"] + 1}'

    if isinstance(model_config["retina_index"], int):
        dataloader_config["retina_index"] = f'0{dataloader_config["retina_index"] + 1}'
    assert model_config["retina_index"] == dataloader_config["retina_index"]

    print(f'model config retina index: {model_config["retina_index"]}')
    print(f'dataloader config retina index: {dataloader_config["retina_index"]}')
    assert model_config["retina_index"] == dataloader_config["retina_index"]
    fancy_nonlin = model_config['readout_nonlinearity'] == 'parametrized_softplus'
    multi_nonlin = model_config['readout_nonlinearity'] == 'multi_softplus'
    if regularizer_start > 0:
        model_config[
            "directory_prefix"
        ] = f'{model_config["directory_prefix"]}_rs_{regularizer_start}'

    if isinstance(model_config['hidden_channels'], str):
        if model_config["hidden_channels"].isdigit():
            model_config["hidden_channels"] = int(model_config["hidden_channels"])
        else:
            model_config["hidden_channels"] = model_config["hidden_channels"].split("x")
            if directory_prefix == "input_temporal":
                directory_prefix = "input_temporal_varied_channels"
            else:
                directory_prefix = "varied_channels"
    elif isinstance(model_config['hidden_channels'], int):
        model_config['hidden_channels'] = (model_config['hidden_channels'],) * model_config["layers"]

    assert len(model_config["hidden_channels"]) == model_config["layers"]
    if model_config["spatial_input_kern"] is not None:
        model_config["input_kern"] = (
            dataloader_config["num_of_frames"],
            model_config["spatial_input_kern"],
            model_config["spatial_input_kern"],
        )

    else:
        model_config["input_kern"] = (
            dataloader_config["num_of_frames"],
            model_config["input_kern"],
            model_config["input_kern"],
        )

    if (dataloader_config["oracle_correlation_threshold"] is not None) and (
            dataloader_config["oracle_correlation_threshold"] > 0
    ):
        directory_prefix = (
            f'{directory_prefix}_ct_{model_config["oracle_correlation_threshold"]:.2f}'
        )
    if (dataloader_config["explainable_variance_threshold"] is not None) and (
            dataloader_config["explainable_variance_threshold"] > 0
    ):
        directory_prefix = f'{directory_prefix}_ev_{model_config["explainable_variance_threshold"]:.2f}'

    assert (
            dataloader_config["oracle_correlation_threshold"]
            == model_config["oracle_correlation_threshold"]
    )
    assert (
            model_config["explainable_variance_threshold"]
            == dataloader_config["explainable_variance_threshold"]
    )

    if "input_temporal" in directory_prefix:
        model_config["hidden_kern"] = (
            1,
            model_config["hidden_kern"],
            model_config["hidden_kern"],
        )
    elif model_config["spatial_hidden_kern"] is not None:
        model_config["hidden_kern"] = (
            dataloader_config["num_of_hidden_frames"],
            model_config["spatial_hidden_kern"],
            model_config["spatial_hidden_kern"],
        )
    else:
        model_config["hidden_kern"] = (
            dataloader_config["num_of_hidden_frames"],
            model_config["hidden_kern"],
            model_config["hidden_kern"],
        )

    if basepath is None:
        basepath = Path(__file__).parent.parent

    if log_dir == "None":
        log_dir = Path(__file__).parent.parent

    os.listdir(f"{basepath}")
    print("basepath", basepath)

    data_type = config["data_type"]

    dataset_fn = dataloader_fn
    dataloader_config = dict(dataloader_config)

    dataloaders = builder.get_data(
        dataset_fn=dataset_fn,
        dataset_config=dataloader_config
    )

    first_session_ID = list((dataloaders["train"].keys()))[0]
    print(first_session_ID)
    a_dataloader = dataloaders["train"][first_session_ID]

    inputs, targets = next(iter(a_dataloader))
    if len(inputs.shape) == 6:
        inputs = inputs[0]
    inputs = inputs[0]

    max_coordinate = None
    img_h = inputs.shape[-2]
    img_w = inputs.shape[-1]

    size = inputs.shape[1], img_h, img_w

    if dataloader_config["retina_index"] is None:
        retina_str = "all"
    else:
        retina_str = dataloader_config["retina_index"]

    if wandb_run is None:
        name = f'run_{date.today()}{np.random.randint(0,10000)}'
    else:
        name = f'{date.today()}_{wandb_run.name}'

    model_dir = f'models/{directory_prefix}_cnn/{data_type}/retina{retina_str}/cell_{dataloader_config["cell_index"]}/{name}'
    model_dir = model_dir.strip(' ')
    print(model_dir)

    optimizer_config = dict(lr=lr, weight_decay=0.0)

    print(dataloaders)

    print("input shape:", size)
    seed = model_seed if seed is None else seed
    model_fn = eval(model_fn)
    print("model fn: ", model_fn)
    model = builder.get_model(
        model_fn, {"config_dict": model_config}, seed=seed, dataloaders=dataloaders
    )

    model = model.double()
    model = model.to(device)
    if ('freeze_first_layer' in model_config.keys()) and model_config["freeze_first_layer"]:
        model.freeze_first_layer()

    if loss == 'poisson':
        loss_function = nn.PoissonNLLLoss(log_input=False, reduction="sum")
        loss_function_config = dict(
            loss_function=nn.PoissonNLLLoss, log_input=False, reduction="sum"
        )
    elif loss == 'mse':
        loss_function = nn.MSELoss()
        loss_function_config = dict()

    else:
        raise ValueError('only poisson and mse losses implemented')

    if optimizer_type == 'adam':
        optimizer = optim.Adam(model.parameters(), **optimizer_config)
        optimizer_config = dict(optimizer=optim.Adam, **optimizer_config)
    elif optimizer_type == 'sgd':
        optimizer = optim.SGD(model.parameters(), **optimizer_config)
        optimizer_config = dict(optimizer=optim.Adam, **optimizer_config)
    else:
        'setting default optimizer to adam'
        optimizer = optim.Adam(model.parameters(), **optimizer_config)
        optimizer_config = dict(optimizer=optim.Adam, **optimizer_config)

    if scheduler_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=scheduler_patience, min_lr=1e-20
     )

        scheduler_config = dict(
            scheduler=optim.lr_scheduler.ReduceLROnPlateau,
            mode="min",
            patience=scheduler_patience,
            verbose=True,
            min_lr=1e-20
        )

    elif scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000)
        scheduler_config = {'T_max': 1000}

    elif scheduler_type == 'cosine_warmup':
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=1000,
                                                                   eta_min=1e-8, T_mult=2)
        scheduler_config = {'T_0': 1000, "eta_min": 1e-8, 'T_mult': 2}

    else:
        scheduler = None
        scheduler_config=None

    weight_dir = f"{log_dir}/{model_dir}/weights/seed_{seed}"
    stats_dir = f"{log_dir}/{model_dir}/stats/seed_{seed}"
    config_dir = f"{log_dir}/{model_dir}/config/seed_{seed}"

    config_dict = dict(
        epochs=epochs,
        base_path=basepath,
        config=config,
        img_w=img_w,
        img_h=img_h,
        model_dir="/".join(model_dir.split("/")[:-1]),
        log_dir=log_dir,
        size=size,
        scheduler_config=scheduler_config,
        optimizer_config=optimizer_config,
        loss_function_config=loss_function_config,
        model_config=model_config,
        dataloader_config=dataloader_config,
        model_name=model_dir.split("/")[-1],
        wandb_url = wandb_run.url if wandb_run is not None else None
    )

    Path(weight_dir).mkdir(exist_ok=True, parents=True)
    Path(stats_dir).mkdir(exist_ok=True, parents=True)
    Path(config_dir).mkdir(exist_ok=True, parents=True)

    with open(f"{config_dir}/config.yaml", "w") as file:
        yaml.dump(config_dict, file)
    if wandb_log:
        wandb.config.update({"seed": seed})
        wandb.config.update({'model_name': model_dir.split("/")[-1]})
        wandb.config.update({'config_file': config_file})

    n_iterations = len(LongCycler(dataloaders["train"]))
    if trained_model is None:
        trainer = BaseTrainer(
        epochs=epochs,
        dataloaders=dataloaders,
        dataset_config=dataloader_config,
        model=model,
        optimizer=optimizer,
        loss_function=loss_function,
        scheduler=scheduler,
        device=device,
        model_dir=model_dir,
        weight_dir=weight_dir,
        stats_dir=stats_dir,
        stopper_patience=stopper_patience,
        regularizer_start=regularizer_start,
        size=size,
        max_coordinate=max_coordinate,
        img_h=img_h,
        img_w=img_w,
        config_dict=config_dict,
        wandb_log=wandb_log,
        n_iterations=n_iterations,
        fancy_nonlin=fancy_nonlin,
        multi_nonlin=multi_nonlin,
        learn_filter=learn_filter,
        save_every_epoch=save_every_epoch,
        split_feature_training=model_config['split_feature_training'] if 'split_feature_training' in model_config.keys() else False,
        split_feature_start=model_config['start_feature_training'] if 'start_feature_training' in model_config.keys() else None,
    )
        trainer.train()