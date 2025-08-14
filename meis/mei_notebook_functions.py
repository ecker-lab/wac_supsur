import numpy as np
from meis.visualizer import get_logged_suppressive_surrounds, get_ensemble_activation
from models.helper_functions import get_model_and_dataloader_based_on_setting, get_center_coordinates
import matplotlib.pyplot as plt
import json
import pickle
import yaml
import torch
from tqdm import tqdm
from scipy.ndimage import gaussian_filter

from utils.global_functions import PROJECT_DIR, MEI_DIR, SMEI_DIR, DATA_DIR


def get_self_mei(smei_dict, cell, k_params, e_mei_norm='3.5', seed='10 18 66 130 258'):
    mei_surround = smei_dict.mei_dicts[seed].get_masked_sup_sur(cell, e_mei_norm, k_params[1],
                                                                center_protection=k_params[2])
    mei_center = smei_dict.mei_dicts[seed].get_e_mei(cell, e_mei_norm, k_params[1], center_protection=k_params[2])
    return mei_center, mei_surround


def adapt_smaller_mei(mei_s, mei_l_shape):
    new_mei_s = np.zeros(mei_l_shape)
    diff = mei_l_shape[2] - mei_s.shape[2]
    new_mei_s[:, :, diff:] = mei_s
    return new_mei_s


def adapt_larger_mei(mei_l, mei_s_shape):
    diff = mei_l.shape[2] - mei_s_shape[2]
    mei_l = mei_l[:, :, diff:]
    return mei_l


def adapt_meis(mei_1, mei_2):
    if mei_1.shape[2] > mei_2.shape[2]:
        mei_l = mei_1
        mei_s = mei_2
    else:
        mei_l = mei_2
        mei_s = mei_1

    new_mei_l = adapt_larger_mei(mei_l, mei_s.shape)
    new_mei_s = adapt_smaller_mei(mei_s, mei_l.shape)
    if mei_1.shape[2] > mei_2.shape[2]:
        return new_mei_l, new_mei_s
    else:
        return new_mei_s, new_mei_l


def get_mei_cross_activations(sta, mei, cell, models, seed, data_key, device='cpu', plot=False):
    if sta.shape != mei.shape:
        adapted_sta, _ = adapt_meis(sta, mei)

    if plot:
        plt.imshow(sta[0, 0, -6], cmap='gray', vmin=-1, vmax=1)
        plt.show()

        plt.imshow(mei[0, 0, -6], cmap='gray', vmin=-1, vmax=1)
        plt.show()

    mei_fr = get_ensemble_activation(models, [int(x) for x in seed.split('_')] if '_' in seed else [int(x) for x in
                                                                                                    seed.split(' ')],
                                     mei, cell,
                                     data_key=data_key, device=device)
    sta_fr = get_ensemble_activation(models, [int(x) for x in seed.split('_')] if '_' in seed else [int(x) for x in
                                                                                                    seed.split(' ')],
                                     sta, cell,
                                     data_key=data_key, device=device)
    return sta_fr, mei_fr


def padd_sta(sta, mei):
    temporal_variances = np.var(mei.numpy(), axis=2)
    max_coordinate = np.unravel_index(np.argmax(temporal_variances), shape=temporal_variances.shape)
    padded_sta = np.zeros(mei.shape)
    # print(mei.shape)
    if mei.shape[2] >= sta.shape[0]:
        padded_sta[:, :, mei.shape[2] - sta.shape[0]:,
        max_coordinate[-2] - sta.shape[-1] // 2:max_coordinate[-2] + sta.shape[-1] // 2 + 1,
        max_coordinate[-1] - sta.shape[-2] // 2:max_coordinate[-1] + sta.shape[-2] // 2 + 1] = sta
    else:
        padded_sta[:, :, :, max_coordinate[-2] - sta.shape[-1] // 2:max_coordinate[-2] + sta.shape[-1] // 2 + 1,
        max_coordinate[-1] - sta.shape[-2] // 2:max_coordinate[-1] + sta.shape[-2] // 2 + 1] = sta[
                                                                                               sta.shape[0] - mei.shape[
                                                                                                   2]:]
    return padded_sta


def get_mei_sta_activations(stas, smei_dict, models, cell_names, seed, k_params, e_mei_norm, data_key,
                            device='cpu', plot=False, smoothen=False):
    activations = {}
    for cell_index, cell_name in tqdm(enumerate(cell_names), total=len(cell_names)):
        mei, _ = get_self_mei(smei_dict, cell_index, k_params, e_mei_norm, seed)
        if mei is None:
            print(f'none MEI, cell {cell_index}, {cell_name}')
            continue

        sta = stas[cell_name]
        if len(sta) == 2:
            if smoothen:
                sta = gaussian_filter(sta[0], sigma=1.0), sta[1]
            sta = np.einsum('wh,t->twh', sta[0], sta[1])
            sta = padd_sta(sta, mei)
            sta /= np.max(np.abs(sta))
            n = np.linalg.norm(sta)

            sta *= float(e_mei_norm) / n
            # print(sta.shape)
        sta_fr, mei_fr = get_mei_cross_activations(sta, mei, cell_index, models, seed, data_key, device, plot=plot)
        activations[cell_name] = sta_fr, mei_fr
    return activations


def get_cross_activation(dict1, dict2, models1, models2, cell, k_params1, k_params2, seed1, seed2,
                         e_mei_norm1='3.5', e_mei_norm2='3.5',
                         data_key='01',
                         device='cpu', plot=False, flip=False):
    if isinstance(cell, tuple):
        cell1 = cell[0]
        cell2 = cell[1]
    else:
        cell1 = cell
        cell2 = cell
    mei_1, smei_1 = get_self_mei(dict1, cell1, k_params1, e_mei_norm1, seed=seed1)
    mei_2, smei_2 = get_self_mei(dict2, cell2, k_params2, e_mei_norm2, seed=seed2)

    if mei_1.shape != mei_2.shape:
        adapted_mei_1, adapted_mei_2 = adapt_meis(mei_1, mei_2)
        adapted_smei_1, adapted_smei_2 = adapt_meis(smei_1, smei_2)

        adapted_smei_2 = adapted_smei_2.numpy() if isinstance(adapted_smei_2, torch.Tensor) else adapted_smei_2
        adapted_mei_2 = adapted_mei_2.numpy() if isinstance(adapted_mei_2, torch.Tensor) else adapted_mei_2

        if flip:
            adapted_mei_1 = np.flip(adapted_mei_1, axis=1)
            adapted_mei_2 = np.flip(adapted_mei_2, axis=1)
            adapted_smei_1 = np.flip(adapted_smei_1, axis=1)
            adapted_smei_2 = np.flip(adapted_smei_2, axis=1)
        # print('adapted:', adapted_mei_1.shape, adapted_mei_2.shape)
    else:
        adapted_mei_1 = mei_1
        adapted_mei_2 = mei_2
        adapted_smei_1 = smei_1
        adapted_smei_2 = smei_2
    if plot:
        plt.imshow((adapted_mei_2 + adapted_smei_2)[0, 0, -6], cmap='gray')
        plt.show()

        plt.imshow((adapted_mei_1 + adapted_smei_1)[0, 0, -6], cmap='gray')
        plt.show()
    mei_fr_1 = get_ensemble_activation(models1, [int(x) for x in seed1.split('_')] if '_' in seed1 else [int(x) for x in
                                                                                                         seed1.split(
                                                                                                             ' ')],
                                       mei_1, cell1,
                                       data_key=data_key, device=device)
    smei_fr_1 = get_ensemble_activation(models1,
                                        [int(x) for x in seed1.split('_')] if '_' in seed1 else [int(x) for x in
                                                                                                 seed1.split(' ')],
                                        mei_1 + smei_1, cell1,
                                        data_key=data_key, device=device)
    mei_fr_2 = get_ensemble_activation(models2, [int(x) for x in seed2.split('_')] if '_' in seed2 else [int(x) for x in
                                                                                                         seed2.split(
                                                                                                             ' ')],
                                       mei_2, cell2,
                                       data_key=data_key, device=device)
    smei_fr_2 = get_ensemble_activation(models2,
                                        [int(x) for x in seed2.split('_')] if '_' in seed2 else [int(x) for x in
                                                                                                 seed2.split(' ')],
                                        mei_2 + smei_2, cell2,
                                        data_key=data_key, device=device)

    cross_mei_fr_1 = get_ensemble_activation(models1,
                                             [int(x) for x in seed1.split('_')] if '_' in seed1 else [int(x) for x in
                                                                                                      seed1.split(' ')],
                                             adapted_mei_2, cell1,
                                             data_key=data_key, device=device)
    cross_mei_fr_2 = get_ensemble_activation(models2,
                                             [int(x) for x in seed2.split('_')] if '_' in seed2 else [int(x) for x in
                                                                                                      seed2.split(' ')],
                                             adapted_mei_1, cell2,
                                             data_key=data_key, device=device)

    cross_smei_fr_1 = get_ensemble_activation(models1,
                                              [int(x) for x in seed1.split('_')] if '_' in seed1 else [int(x) for x in
                                                                                                       seed1.split(
                                                                                                           ' ')],
                                              adapted_mei_2 + adapted_smei_2, cell1, data_key=data_key, device=device)
    cross_smei_fr_2 = get_ensemble_activation(models2,
                                              [int(x) for x in seed2.split('_')] if '_' in seed2 else [int(x) for x in
                                                                                                       seed2.split(
                                                                                                           ' ')],
                                              adapted_mei_1 + adapted_smei_1, cell2, data_key=data_key, device=device)

    cross_smei_self_mei_fr_1 = get_ensemble_activation(models1,
                                                       [int(x) for x in seed1.split('_')] if '_' in seed1 else [int(x)
                                                                                                                for x in
                                                                                                                seed1.split(
                                                                                                                    ' ')],
                                                       mei_1 + adapted_smei_2, cell1, data_key=data_key, device=device)
    cross_smei_self_mei_fr_2 = get_ensemble_activation(models2,
                                                       [int(x) for x in seed2.split('_')] if '_' in seed2 else [int(x)
                                                                                                                for x in
                                                                                                                seed2.split(
                                                                                                                    ' ')],
                                                       mei_2 + adapted_smei_1, cell2, data_key=data_key, device=device)

    return (mei_fr_1, smei_fr_1, cross_mei_fr_1, cross_smei_fr_1, cross_smei_self_mei_fr_1), (
        mei_fr_2, smei_fr_2, cross_mei_fr_2, cross_smei_fr_2, cross_smei_self_mei_fr_2)


def load_model_and_dataloader(directory, filenames, setting, seeds, device,
                              model_fn='models.MultiRetinalFactorizedEncoder.build_trained',
                              config_dict=None, data_type='marmoset', combined=False):
    models = {}
    dataloader = None
    for i, (seed, filename) in enumerate(zip(seeds, filenames)):
        print(seed)
        dataloader, model, config = get_model_and_dataloader_based_on_setting(
            directory=directory,
            filename=filename,
            performance='validation',
            model_fn=model_fn,
            device=device,
            config_dict=config_dict,
            data_dir=DATA_DIR,
            seed=seed,
            data_type=data_type,
            combined=True if setting == 'combined' else False
        )
        model = model.eval()
        print('setting model to eval')
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(False)
        models[seed] = model, config

    return models, dataloader

def get_smei_dict_from_config(config_name, data_key, cts='1.0'):
    with open(f'{PROJECT_DIR}/configs/{config_name}.json', 'r') as f:
        config = json.load(f)
    cts_str = '' if cts == '1.0' else f'_cts_{cts}'
    smei_file_str = f'{data_key}_{config["retina_index"]}_{config["seed_str"]}' if config[
                                                                                       'retina_index'] == 'all' else f'{config["retina_index"]}_{config["seed_str"]}'
    smei_dict_file = f'{SMEI_DIR}/{config_name}_{smei_file_str}{cts_str}.pkl'
    with open(smei_dict_file, 'rb') as file:
        smei_dict = pickle.load(file)
    return smei_dict


def get_emei_dict_from_config(config_name, data_key):
    with open(f'{PROJECT_DIR}/configs/{config_name}.json', 'r') as f:
        config = json.load(f)
    smei_file_str = f'{data_key}_{config["retina_index"]}_{config["seed_str"]}' if config[
                                                                                       'retina_index'] == 'all' else f'{config["retina_index"]}_{config["seed_str"]}'
    smei_dict_file = f'{SMEI_DIR}/{config_name}_{smei_file_str}.pkl'
    with open(smei_dict_file, 'rb') as file:
        smei_dict = pickle.load(file)
    return smei_dict


def get_all_meis(smei_dict, e_mei_norm, k_params):
    meis = {}
    seeds = smei_dict.mei_dicts.keys()
    if len(seeds) == 1:
        smei_dict = smei_dict.mei_dicts[list(seeds)[0]]
        for cell in smei_dict.smei_dict.keys():
            mei = smei_dict.get_e_mei(cell, e_mei_norm, k_params[1], center_protection=k_params[2])
            meis[cell] = mei
    return meis


