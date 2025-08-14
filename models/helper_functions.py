import yaml

from datasets.stas import unnormalize_source_grid, calculate_position_before_convs
from training.regularizers import TimeLaplaceL23d
from utils.global_functions import PROJECT_DIR, global_config, get_cell_names
from nnfabrik import builder
import os
import models

def get_center_coordinates(model, cell_index, data_key=None):
    if data_key is None:
        learned_position = model.readout.grid[0, cell_index, 0, :].clone().detach().cpu()
        learned_position = unnormalize_source_grid(
            learned_position.detach().cpu(),
            model.core.get_output_shape(
                model.config_dict["in_shapes_dict"][
                    f"0{model.config_dict['retina_index'] + 1}"
                ]
            ),
        )
    else:
        learned_position = model.readout[data_key].grid[0, cell_index, 0, :].clone().detach().cpu()
        learned_position = unnormalize_source_grid(
            learned_position.detach().cpu(),
            model.core.get_output_shape(
                model.config_dict["in_shapes_dict"][data_key]
            ),
        )

    input_position, size = calculate_position_before_convs(
        model_config=model.config_dict, center=learned_position
    )
    return input_position, size


def get_model_and_dataloader(
        directory,
        filename,
        model_fn="models.BasicEncoder.build_trained",
        device="cpu",
        data_dir=None,
        dataloader_config=None,
        test=False,
        seed=None,
        config_dict=None,
        data_type="salamander",
        freeze=True,
        fancy_nonlin=False,
        model_filename='best_model.m',
        combined=False,
        get_dataloader=True
):
    model_config, config, home_dir, config_dict, dataloader_dims = config_init(config_dict=config_dict,
                                                              directory=directory,
                                                              data_dir=data_dir,
                                                              filename=filename,
                                                              seed=seed)
    if fancy_nonlin:
        model_config['fancy_nonlin'] = True
    dataset_fn = "datasets.white_noise_loader"
    config["base_path"] = home_dir
    if dataloader_config is None:
        if not combined:
            dataloader_config = config["dataloader_config"]
        else:
            dataloader_config = config['dataloader_config']['white_noise_loader_config']
        if isinstance(config_dict["training_img_dir"], dict):
            dataloader_config['train_image_path'] = {k: os.path.join(home_dir, v) for k, v in config_dict["training_img_dir"].items()}
            dataloader_config["test_image_path"] = {k: os.path.join(home_dir, v) for k, v in config_dict["test_img_dir"].items()}
        else:
            dataloader_config["train_image_path"] = f'{home_dir}/{config_dict["training_img_dir"]}'
            dataloader_config[
        "test_image_path"
    ] = f'{home_dir}/{config_dict["test_img_dir"]}'
    if test:
        dataloader_config["time_chunk_size"] = 1

    print(f"data_dir: {home_dir}")
    dataloader_config[
        "neuronal_data_dir"
    ] = f"{home_dir}/{data_type}_data/responses/"
    dataloader_config["config"] = config_dict
    dataloader_config['crop'] = model_config['config']['big_crops']['01']
    if dataloader_config['retina_index'] is not None:
        dataloader_config["config"]["big_crops"]["01"] = model_config['config']['big_crops']['01']
        dataloader_config["crop"] = model_config['config']['big_crops']['01']

    model_fn = eval(model_fn)

    dataloaders, model = build_model_and_dataloder(dataset_fn=dataset_fn,
                                                   dataloader_config=dataloader_config,
                                                   model_fn=model_fn, model_config=model_config,
                                                   directory=directory, filename=filename,
                                                   home_dir=home_dir, device=device, seed=seed,
                                                   freeze=freeze, model_filename=model_filename,
                                                   dataloader_dims=dataloader_dims,
                                                   get_dataloader=get_dataloader, nm=False)
    return dataloaders, model, config

def build_model_and_dataloder(dataset_fn, dataloader_config, model_fn,
                              model_config,
                              directory, filename, home_dir, device, seed,
                              freeze, flip_sta=False, model_filename='best_model.m',
                              dataloader_dims=None, get_dataloader=True,
                              nm=False):
    if (dataloader_dims is None) or get_dataloader:
        dataloaders = builder.get_data(dataset_fn, dataloader_config)
    else:
        dataloaders=None
    model = builder.get_model(
        model_fn,
        model_config={
            "model_dir": directory,
            "model_name": filename,
            "data_dir": home_dir,
            "device": device,
            'filename': model_filename,
            'dataloader_dims': dataloader_dims,
            'nm': nm
        },
        dataloaders=dataloaders,
        seed=seed,

    )
    model_config[
        "core.temporal_regulazirer.laplace.filter"
    ] = TimeLaplaceL23d().laplace.filter
    if 'flip_sta' not in model_config:
        model_config['flip_sta'] = flip_sta

    model = model.double()
    if freeze:
        model.eval()
        for name, parameter in model.named_parameters():
            parameter.requires_grad = False

    return dataloaders, model


def config_init(config_dict, data_dir, directory, filename, seed):
    if config_dict is None:
        print('ATTENTION, loading global config, i.e. the one for salamander')
        config_dict = global_config
    if data_dir is None:
        home_dir = PROJECT_DIR
    else:
        home_dir = data_dir
    with open(f"/{directory}/{filename}/config/seed_{seed}/config.yaml", "r") as config_file:
        model_related_config = yaml.unsafe_load(config_file)

    model_config = model_related_config["model_config"]
    model_config["readout_type"] = "isotropic"
    if "readout" in model_config.keys():
        del model_config["readout"]
    if data_dir is None:
        model_config["data_dir"] = PROJECT_DIR
    else:
        model_config["data_dir"] = data_dir
    model_config["padding"] = 0
    model_config["base_path"] = f"{home_dir}"

    if "spatial_dilation" not in model_config.keys():
        model_config["spatial_dilation"] = 1
        model_config["temporal_dilation"] = 1

    if model_config["spatial_input_kern"] is None:
        return None, None, None
    if 'fixation_file' in config_dict.keys():
        if isinstance(model_config['retina_index'], str):
            data_keys = [model_config['retina_index']]
        else:
            data_keys = config_dict['fixation_file'].keys()
    else:
        if isinstance(model_config['retina_index'], str):
            data_keys = [model_config['retina_index']]
        else:
            if 'white_noise_loader_config' in model_related_config['dataloader_config'].keys():
                data_keys = model_related_config['dataloader_config']['white_noise_loader_config']['train_image_path'].keys()
            else:
                data_keys = model_related_config['dataloader_config']['train_image_path'].keys()
    n_neurons_dict = {key: len(get_cell_names(key, config_dict, model_config['oracle_correlation_threshold'], model_config['explainable_variance_threshold'])) for key in
                      data_keys}
    in_shapes_dict = {key: (model_config['hidden_channels'][-1], ) + model_related_config['size'] for key in data_keys}
    input_channels = [1]
    dataloader_dims = n_neurons_dict, in_shapes_dict, input_channels

    return model_config, model_related_config, home_dir, config_dict, dataloader_dims

def get_model_and_dataloader_for_nm(
        directory,
        filename,
        model_fn="models.BasicEncoder.build_trained",
        device="cpu",
        data_dir=None,
        seed=None,
        test=False,
        config_dict=None,
        data_type="salamander",
        dataloader_config=None,
        stimulus_seed=None,
        fixation_file=None,
        num_of_trials_to_use=None, #change to None
        freeze=True,
        fancy_nonlin=False,
        time_chunk_size=None,
        batch_size=None,
        flip_sta=None,
        model_filename='best_model.m',
        combined = False,
        get_dataloader=True
):
    print(data_dir, 'data dir')
    model_config, config, home_dir, config_dict, dataloader_dims = config_init(
        config_dict, data_dir,
        directory=directory,
        filename=filename, seed=seed)

    if "config" not in model_config.keys():
        model_config["config"] = config_dict
    else:
        config_dict = model_config["config"]
    if fancy_nonlin is not None:
        model_config['fancy_nonlin'] = fancy_nonlin
    dataset_fn = "datasets.frame_movie_loader"
    config["base_path"] = home_dir
    if dataloader_config is None:
        if not combined:
            dataloader_config = config["dataloader_config"]
        else:
            print(config.keys())
            print(config['dataloader_config'].keys())
            dataloader_config = config['dataloader_config']['natural_movie_loader_config']
            dataloader_config['config'] = config_dict
    dataloader_config["basepath"] = f"{home_dir}"

    dataloader_config[
        "img_dir_name"
    ] = f'/{home_dir}/{dataloader_config["config"]["image_path"]}'
    dataloader_config[
        "all_image_path"
    ] = f'/{home_dir}/{dataloader_config["config"]["image_path"]}'
    dataloader_config[
        "neuronal_data_dir"
    ] = f'{home_dir}/{dataloader_config["config"]["response_path"]}'
    if fixation_file is not None:
        dataloader_config["config"]["fixation_file"][f"0{model_config['retina_index']}"] = fixation_file
    if stimulus_seed is not None:
        dataloader_config["stimulus_seed"] = stimulus_seed
    if batch_size is not None:
        dataloader_config["batch_size"] = batch_size
    if time_chunk_size is not None:
        dataloader_config['time_chunk_size'] = time_chunk_size
    print(f"data_dir: {PROJECT_DIR}")
    dataloader_config[
        "neuronal_data_dir"
    ] = f"{home_dir}/{data_type}_data/responses/"
    dataloader_config["config"] = config_dict
    if num_of_trials_to_use is not None:
        dataloader_config["num_of_trials_to_use"] = num_of_trials_to_use

    model_fn = eval(model_fn)
    dataloaders, model = build_model_and_dataloder(dataset_fn=dataset_fn,
                                                   dataloader_config=dataloader_config,
                                                   model_fn=model_fn, model_config=model_config,
                                                   directory=directory, filename=filename,
                                                   home_dir=home_dir, device=device, seed=seed,
                                                   freeze=freeze, flip_sta=False if flip_sta is None else flip_sta,
                                                   model_filename=model_filename, nm=True,
                                                   dataloader_dims=dataloader_dims, get_dataloader=get_dataloader)

    return dataloaders, model, config



def get_model_and_dataloader_based_on_setting(directory,
                                              filename,
                                              model_fn,
                                              device,
                                              data_dir,
                                              performance,
                                              seed,
                                              data_type,
                                              config_dict,
                                              dataloader_config=None,
                                              stimulus_seed=None,
                                              fixation_file=None,
                                              freeze=True,
                                              fancy_nonlin=False,
                                              time_chunk_size=None,
                                              batch_size=None,
                                              model_filename='best_model.m',
                                              combined=False,
                                              get_dataloader=True,
                                              ):

    dataloaders, model, config = get_model_and_dataloader_for_nm(
        directory,
        filename,
        model_fn=model_fn,
        device=device,
        data_dir=data_dir,
        test=performance == "test",
        seed=seed,
        data_type=data_type,
        dataloader_config=dataloader_config,
        config_dict=config_dict,
        stimulus_seed=stimulus_seed,
        fixation_file=fixation_file,
        freeze=freeze,
        fancy_nonlin=fancy_nonlin,
        time_chunk_size=time_chunk_size,
        batch_size=batch_size,
        model_filename=model_filename,
        combined=combined,
        get_dataloader=get_dataloader
    )

    return dataloaders, model, config
