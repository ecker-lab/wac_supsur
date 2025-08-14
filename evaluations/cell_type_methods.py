import numpy as np
import pandas
import pickle
import os

from utils.global_functions import CELL_INFO


def get_translation_dict(retina):
    if retina == '01':
        return {0: 0, 2: 2, 3: 2, 4: 24, 6: 2, 29: 3, 28: 4}
    elif retina == '04':
        return {0: 1, 1: 4, 2: -1, 5: 0, 3: -1, 4: -1}
    else:
        raise ValueError(f'No translation dict for retina {retina}')


def translate_cell_types(cell_types, translation_dict):
    for i in range(cell_types.shape[0]):
        if cell_types[i][1].item() in translation_dict.keys():
            cell_types[i, 3] = int(translation_dict[cell_types[i][1].item()])
        else:
            cell_types[i, 3] = cell_types[i][1]
    return cell_types


def get_retina_cell_types(retina, path=None):
    if path is None:
        path = CELL_INFO
    if retina == '01':
        cell_types = np.load(f'{path}/SN_cell_classification.npy')
    elif retina == '04':
        cell_types = np.load(f'{path}/ON_DS_cell_classification.npy')
    else:
        raise ValueError(f'cell types for retina {retina} not defined')

    return cell_types


def get_cell_types(retina):
    cell_types = get_retina_cell_types(retina)
    g_cell_types = np.zeros((cell_types.shape[0], cell_types.shape[1] + 1))
    g_cell_types[:, :-1] = cell_types
    cell_types = translate_cell_types(g_cell_types, get_translation_dict(retina))
    return cell_types[:, [0, -1]]


def get_midget_cell_names(cell_types):
    return cell_types[cell_types[:, 1] == 0, 0]


def get_parasol_off_cell_names(cell_types):
    return cell_types[cell_types[:, 1] == 1, 0]


def get_large_off_cell_names(cell_types):
    return cell_types[cell_types[:, 1] == 2, 0]


def get_parasol_on_cell_names(cell_types):
    return cell_types[cell_types[:, 1] == 4, 0]


def get_cell_type_dict(retinas):
    cell_names = {}
    for retina in retinas:
        cell_names[retina] = {}
        cell_types = get_cell_types(retina)
        cell_names[retina]['m'] = get_midget_cell_names(cell_types)
        cell_names[retina]['p_off'] = get_parasol_off_cell_names(cell_types)
        cell_names[retina]['l'] = get_large_off_cell_names(cell_types)
        cell_names[retina]['p_on'] = get_parasol_on_cell_names(cell_types)
    return cell_names


def get_cell_indices(cell_type_dict, cell_names):
    cell_indices = {}
    for k, v in cell_type_dict.items():
        cell_indices[k] = [i for i, x in enumerate(cell_names) if x in v]
    return cell_indices


def get_cell_index_dict(cell_type_dict, cell_names_list):
    cell_indices_dict = {}
    for retina, cell_names in zip(cell_type_dict.keys(), cell_names_list):
        cell_indices_dict[retina] = get_cell_indices(cell_type_dict[retina], cell_names)

    return cell_indices_dict


def get_size_df(path=None):
    if path is None:
        path = CELL_INFO
    df = pandas.read_csv(
        os.path.join(path, 'cell_types.csv'), sep='\t')
    return df


def get_mean_size(cell_names, df):
    nm_sizes = []
    wn_sizes = []
    for r, r_cell_names in cell_names.items():
        nm_sizes += df[(df['retina'] == int(r)) & (df['cell_name'].isin(r_cell_names))]['nm_size'].tolist()
        wn_sizes += df[(df['retina'] == int(r)) & (df['cell_name'].isin(r_cell_names))]['wn_size'].tolist()
    return nm_sizes, wn_sizes


def get_diam_from_size(size):
    diam = size / (4 * np.pi * 900)
    return diam


def get_cell_type(cell_index, retina, cell_type_dict):
    if cell_index in cell_type_dict[retina]['m']:
        return 'm'
    elif cell_index in cell_type_dict[retina]['p_off']:
        return 'p_off'
    elif cell_index in cell_type_dict[retina]['l']:
        return 'l'
    elif cell_index in cell_type_dict[retina]['p_on']:
        return 'p_on'
    else:
        return None

def get_cell_type_size_dict(path=None):
    if path is None:
        path = CELL_INFO
    with open(os.path.join(path, 'cell_type_size_dict.pkl'), 'rb') as f:
        cell_type_size_dict =  pickle.load(f)
    return cell_type_size_dict







