import json
import yaml
import torch
import numpy as np
from tqdm import tqdm

from neuralpredictors.training import LongCycler
from models.helper_functions import get_model_and_dataloader_based_on_setting
from training.measures import correlation
from training.train_steps import model_step
from utils.global_functions import PROJECT_DIR, get_cell_names, DATA_DIR, LOG_DIR

def get_multiretinal_performance_for_single_cells(dataloaders,
                                                  model,
                                                  device,
                                                  rf_size,
                                                  max_coordinate=None,
                                                  img_h=150,
                                                  img_w=200,
                                                  performance="validation"):
    all_responses = {data_key: [] for data_key in dataloaders[performance].keys()}
    all_predictions = {data_key: [] for data_key in dataloaders[performance].keys()}
    model.to(device)
    model.eval()
    n_iterations = len(LongCycler(dataloaders[performance]))
    with torch.no_grad():
        for batch_no, (data_key, data) in tqdm(
                enumerate(LongCycler(dataloaders[performance])),
                total=n_iterations,
        ):
            images = data[0]
            responses = data[1]
            images = images.double().to(device)
            responses = responses.transpose(1, 2)
            responses = torch.flatten(responses, start_dim=0, end_dim=1).to(device)
            responses = responses.to(device)
            if device == "cpu":
                all_responses[data_key].append(responses.detach().numpy())
            else:
                all_responses[data_key].append(responses.detach().cpu().numpy())
            output = model_step(
                images=images,
                model=model,
                max_coordinate=max_coordinate,
                rf_size=rf_size,
                h=img_h,
                w=img_w,
                data_key=data_key
            )

            if device == "cpu":
                all_predictions[data_key].append(output.detach().numpy())

            else:
                all_predictions[data_key].append(output.detach().cpu().numpy())
        correlations = {}
        for data_key in dataloaders[performance].keys():
            correlations[data_key] = torch.squeeze(
                correlation(
                    torch.tensor(np.concatenate(all_predictions[data_key])),
                    torch.tensor(np.concatenate(all_responses[data_key])),
                    eps=1e-12,
                )
            )

            print('corr shape', correlations[data_key].shape)
            all_predictions[data_key] = np.concatenate(all_predictions[data_key])
            all_responses[data_key] = np.concatenate(all_responses[data_key])

    return correlations, all_predictions, all_responses



def get_multiretinal_cnn_perofrmance_dict(
        filename,
        setting='wn',
        performance='validation',
        directory_prefix='multiretinal_factorized',
        data_type='salamander',
        model_dir=None,
        model_fn='models.MultiRetinalFactorizedEncoder.build_trained',
        device="cpu",
        data_dir=None,
        seed=None,
        config_dict=None,
        fixation_file=None,
        stimulus_seed=None,
        excluded_cells=None,
        fancy_nonlin=False,
        combined=False,
        batch_size=None,
        time_chunk_size=None,
        retina_index='all',

):
    directory = f"{model_dir if model_dir is not None else LOG_DIR}/models/{directory_prefix}_cnn/{data_type}/retina{retina_index}/cell_None/"
    dataloaders, model, config = get_model_and_dataloader_based_on_setting(
        directory=directory,
        filename=filename,
        model_fn=model_fn,
        device=device,
        data_dir=data_dir,
        seed=seed,
        data_type=data_type,
        config_dict=config_dict,
        fixation_file=fixation_file,
        stimulus_seed=stimulus_seed,
        performance=performance,
        fancy_nonlin=fancy_nonlin,
        combined=combined,
        batch_size=batch_size, time_chunk_size=time_chunk_size

    )
    correlations, all_predictions, all_responses = get_multiretinal_performance_for_single_cells(
        dataloaders=dataloaders,
        model=model,
        device=device,
        rf_size=(model.config_dict["img_h"], model.config_dict["img_w"]),
        img_h=model.config_dict["img_h"],
        img_w=model.config_dict["img_w"],
        performance=performance
    )
    cell_names = {}
    cell_dict = {}
    all_cells = []
    if (setting != 'nm') or (setting != 'wn'):
        setting_str = f'_{setting}'
    else:
        setting_str = ''
    for data_key in correlations.keys():
        reliable_correlatins = []
        if excluded_cells is None:
            data_key_ec = {data_key: []}
        else:
            data_key_ec = excluded_cells[data_key]
        print(data_key_ec)
        cell_names[data_key] = [x for x in get_cell_names(retina_index=int(data_key) - 1,
                                                          explained_variance_threshold=model.config_dict[
                                                              "explainable_variance_threshold"
                                                          ],
                                                          correlation_threshold=model.config_dict[
                                                              "oracle_correlation_threshold"],
                                                          config=model.config_dict["config"], ) if x not in data_key_ec]
        print(len(cell_names[data_key]))

        cell_dict[data_key] = {}
        for i, cell in enumerate(cell_names[data_key]):
            cell_dict[data_key][cell] = correlations[data_key][i]
            reliable_correlatins.append(correlations[data_key][i])

        np.save(f"{directory}/{filename}/stats/seed_{seed}/cell_ids_retina_{data_key}{setting_str}.npy",
                cell_names[data_key])
        np.save(
            f"{directory}/{filename}/stats/seed_{seed}/{performance}_correlations_retina_{data_key}{setting_str}.npy",
            correlations[data_key],
        )
        print(
            f"saved_correlations to {directory}/{filename}/stats/seed_{seed}/{performance}_correlations_{data_key}{setting_str}.npy"
        )
        print(f'retina: {data_key}')
        for cell_name, corr in zip(cell_names[data_key], correlations[data_key]):
            print(f'cell: {cell_name} - corr: {corr}')
        print(f'reliable mean: {np.mean(reliable_correlatins)}')
        print(np.mean(correlations[data_key].detach().numpy()))
        all_cells += list(reliable_correlatins)
    print(f'{setting} per cell avg: {np.mean(all_cells)}')
    return correlations, all_predictions, all_responses, cell_dict


if __name__ == '__main__':
    data_dir = DATA_DIR
    model_dir = LOG_DIR
    config_files = ['test_cnn']

    # Loading config files that describe the trained model settings
    for config_file in config_files:
        with open(f'/{PROJECT_DIR}/configs/{config_file}.json', 'r') as f:
            config = json.load(f)

        filenames = config['filenames']
        retina_index = config['retina_index']

        seeds = config['seeds']
        setting = config['setting']
        config_dict_file = config['config_dict_file']
        directory_prefix = config['directory_prefix']
        combined = False

        retina_index = 'all' if retina_index == 'None' else retina_index
        for i, (file, seed) in enumerate(zip(filenames, seeds)):
            # Loading the config dict that contains the initial dataloading and model settings
            with open(f'{PROJECT_DIR}/configs/{config_dict_file}.yaml', 'rb') as cf:
                config_dict = yaml.unsafe_load(cf)
            cell_names = get_cell_names(retina_index, config_dict, explained_variance_threshold=0.15)
            print(cell_names)
            _, _, _, cell_dict = get_multiretinal_cnn_perofrmance_dict(
                filename=f'{file}',
                performance='test',
                directory_prefix=f'{directory_prefix}_ev_0.15',
                data_type='marmoset',
                setting=setting,
                data_dir=data_dir,
                model_dir=f'{model_dir}/',
                config_dict=config_dict,
                seed=seed,
                fixation_file='complete_fixations_seed_2022and2023_s4.txt',
                stimulus_seed=0,
                device='cuda',
                batch_size=24,
                time_chunk_size=70,
                retina_index=retina_index,
                combined=combined
            )

            print(cell_dict)

