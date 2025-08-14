import os
import pickle
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import numpy as np
from matplotlib import pyplot as plt
import torch
from meis.MEI import fit_gaussian


class LoggedEMEI:
    def __init__(self, mei_dir, filename, mei_file, e_mei_norm_value, cell_name, seed, epoch):
        self.mei_dir = mei_dir
        self.filename = filename
        self.e_mei_norm = e_mei_norm_value
        self.cell_name = cell_name
        self.seed = seed
        self.epoch = epoch
        self.mei_file = mei_file
        self.mei, self.activation = None, None
        self.load_mei()

    def load_mei(self):
        self.mei = get_logged_array(os.path.join(self.mei_dir,
                                                 self.filename,
                                                 f"cell_{self.cell_name}",
                                                 self.mei_file,
                                                 f'seed_{self.seed}'),
                                    epoch=self.epoch)
        self.activation = get_logged_array(os.path.join(self.mei_dir, self.filename, f"cell_{self.cell_name}",
                                                        self.mei_file, f'seed_{self.seed}'), epoch=self.epoch,
                                           array_type='activation')


class LoggedSMEI:
    def __init__(self, mei_dir, filename, mei_file, e_mei_norm_value, cell_name, seed, epoch,
                 s_mei_norm_value, s_mei_file, suppressive=True):
        self.e_mei = LoggedEMEI(mei_dir=mei_dir, filename=filename, mei_file=mei_file, e_mei_norm_value=e_mei_norm_value,
                               cell_name=cell_name, seed=seed, epoch=epoch)
        self.s_mei_norm = s_mei_norm_value
        self.s_mei_file = s_mei_file
        if suppressive:
            self.surround_str = 'suppressive'
        else:
            self.surround_str = 'exciting'
        self.load_s_mei()

    def load_s_mei(self):
        self.activation_sup_sur = -1*get_logged_array(
            os.path.join(self.e_mei.mei_dir, self.e_mei.filename,
                         f"cell_{self.e_mei.cell_name}",
                         self.e_mei.mei_file, f'seed_{self.e_mei.seed}',
                         f'{self.surround_str}_surround', self.s_mei_file),
            epoch=self.e_mei.epoch, array_type='activation')
        self.complete_mei = get_logged_array(os.path.join(self.e_mei.mei_dir, self.e_mei.filename,
                         f"cell_{self.e_mei.cell_name}",
                         self.e_mei.mei_file, f'seed_{self.e_mei.seed}',
                         f'{self.surround_str}_surround', self.s_mei_file),
            epoch=self.e_mei.epoch, array_type='whole_mei')
        self.masked_surround = get_logged_array(os.path.join(self.e_mei.mei_dir, self.e_mei.filename,
                         f"cell_{self.e_mei.cell_name}",
                         self.e_mei.mei_file, f'seed_{self.e_mei.seed}',
                         f'{self.surround_str}_surround', self.s_mei_file),
            epoch=self.e_mei.epoch, array_type='masked_surround')
        self.surround = get_logged_array(os.path.join(self.e_mei.mei_dir, self.e_mei.filename,
                         f"cell_{self.e_mei.cell_name}",
                         self.e_mei.mei_file, f'seed_{self.e_mei.seed}',
                         f'{self.surround_str}_surround', self.s_mei_file),
            epoch=self.e_mei.epoch, array_type='state')


class SeedLoggedSMEIDict:
    def __init__(self,  seed, seed_dict, cell_names):
        self.seed = seed
        self.smei_dict = seed_dict
        self.cell_names = cell_names

    def get_cell_arrays(self, cell, e_mei_norm, s_mei_norm, center_protection='1.0'):
        ex_mei = self.get_e_mei(cell=cell, e_mei_norm=e_mei_norm, s_mei_norm=s_mei_norm,
                                center_protection=center_protection)
        whole_mei = self.get_complete_mei(cell=cell, e_mei_norm=e_mei_norm, s_mei_norm=s_mei_norm,
                                          center_protection=center_protection)
        flat_mei = np.sum(np.abs(ex_mei), axis=0)
        mu, cov, _ = fit_gaussian(flat_mei)
        return whole_mei, ex_mei, flat_mei, mu

    def get_e_mei(self, cell,  e_mei_norm, s_mei_norm, center_protection='1.0'):
        return self.smei_dict[cell][e_mei_norm][s_mei_norm][center_protection].e_mei.mei

    def get_e_mei_activation(self, cell, e_mei_norm, s_mei_norm, center_protection='1.0'):
        return self.smei_dict[cell][e_mei_norm][s_mei_norm][center_protection].e_mei.activation

    def get_complete_mei(self, cell,  e_mei_norm, s_mei_norm, center_protection='1.0'):
        return self.smei_dict[cell][e_mei_norm][s_mei_norm][center_protection].complete_mei

    def get_masked_sup_sur(self, cell,  e_mei_norm, s_mei_norm, center_protection='1.0'):
        return self.smei_dict[cell][e_mei_norm][s_mei_norm][center_protection].masked_surround

    def get_s_mei_activation(self, cell, e_mei_norm, s_mei_norm, center_protection='1.0'):
        return self.smei_dict[cell][e_mei_norm][s_mei_norm][center_protection].activation_sup_sur

    def get_seed_ints(self):
        return [int(x) for x in self.seed.split(' ')]

    def get_cell_names(self):
        return self.cell_names

    def get_mei_activations(self, e_mei_norm, s_mei_norm, center_protection='1.0'):
        activations = []
        for cell in self.smei_dict.keys():
            activations.append(self.get_e_mei_activation(cell, e_mei_norm, s_mei_norm, center_protection))
        return activations

    def get_whole_mei_activations(self, e_mei_norm, s_mei_norm, center_protection):
        activations = []
        for cell in self.smei_dict.keys():
            activations.append(self.get_s_mei_activation(cell, e_mei_norm, s_mei_norm, center_protection))
        return activations


class SeedLoggedEMEIDict:
    def __init__(self,  seed, seed_dict, cell_names):
        self.seed = seed
        self.smei_dict = seed_dict
        self.cell_names = cell_names

    def get_cell_arrays(self, cell, e_mei_norm, s_mei_norm, center_protection='1.0'):
        ex_mei = self.get_e_mei(cell=cell, e_mei_norm=e_mei_norm)

        flat_mei = np.sum(np.abs(ex_mei), axis=0)
        mu, cov, _ = fit_gaussian(flat_mei)
        return ex_mei, flat_mei, mu

    def get_e_mei(self, cell,  e_mei_norm, ):
        return self.smei_dict[cell][e_mei_norm].mei

    def get_e_mei_activation(self, cell, e_mei_norm):
        return self.smei_dict[cell][e_mei_norm].activation

    def get_seed_ints(self):
        return [int(x) for x in self.seed.split(' ')]

    def get_cell_names(self):
        return self.cell_names

    def get_mei_activations(self, e_mei_norm):
        activations = []
        for cell in self.smei_dict.keys():
            activations.append(self.get_e_mei_activation(cell, e_mei_norm))
        return activations

    def get_norms_for_cell(self, cell):
        return list(self.smei_dict[cell].keys())

    def get_norm_dict_for_cell(self, cell):
        sorted_norm_act = sorted(self.smei_dict[cell].items(), key=lambda x: float(x[0]))
        norms = list(float(x[0]) for x in sorted_norm_act)
        activations = [float(s_mei[1].activation) for s_mei in sorted_norm_act]
        return norms, activations


class LoggedMEIDict:
    def __init__(self):
        self.mei_dicts = {}

    def add_dict(self, seed, mei_dict):
        self.mei_dicts[seed] = mei_dict


def get_logged_mei_arrays(cell_meis, cell_index, cell_names, mei_dir, filename, string='lr_3', string_2='r01', seed=None, epoch=-1,
                          norms=None):
    if seed is None:
        seed = [8]
    cell_name = cell_names[cell_index]
    epoch=-1
    mei_files = os.listdir(os.path.join(mei_dir, filename, f"cell_{cell_name}"))
    for mei_file in mei_files:
        if (string in mei_file) and (string_2 in mei_file):
            mei_norm = mei_file.split('_')[4]
            if (mei_norm not in norms) and (norms is not None):
                continue
            if cell_index not in cell_meis.keys():
                cell_meis[cell_index] = {}
            logged_e_mei = LoggedEMEI(mei_dir=mei_dir,
                                      filename=filename,
                                      cell_name=cell_name,
                                      mei_file=mei_file,
                                      seed=seed,
                                      epoch=epoch,
                                      e_mei_norm_value=mei_norm,
                                     )
            cell_meis[cell_index][mei_norm] = logged_e_mei
    return cell_meis


def get_logged_suppressive_surrounds(cell_ss, cell_index, cell_names, mei_dir: str, filename: str, mei_strings=None,
                                         supsur_strings=None, epoch=-1, seed=None,
                                        mei_norms=None, s_mei_norms=None, suppressive=True, mask_cut='1.0'):
    if seed is None:
        seed = [8]
    if mei_strings is None:
        mei_strings = []

    if supsur_strings is None:
        supsur_strings = []
        supsur_strings.append(f'maskcut_{mask_cut}')

    cell_name = cell_names[cell_index]
    if suppressive:
        suppressive_str = 'suppressive'
    else:
        suppressive_str = 'exciting'
    mei_files = os.listdir(os.path.join(mei_dir, filename, f"cell_{cell_name}"))
    for mei_file in mei_files:
        if all(string in mei_file for string in mei_strings):
            mei_norm = float(mei_file.split('_')[4])
            if (f'{mei_norm}' not in mei_norms) and (mei_norms is not None):
                continue
            if os.path.isdir(os.path.join(mei_dir, filename, f"cell_{cell_name}", mei_file, f'seed_{seed}',
                                          f'{suppressive_str}_surround')):
                print()
                print(os.listdir(os.path.join(mei_dir, filename, f"cell_{cell_name}", mei_file, f'seed_{seed}',
                                              f'{suppressive_str}_surround')))
                sup_sur_files = [file for file in os.listdir(
                    os.path.join(mei_dir, filename, f"cell_{cell_name}", mei_file, f'seed_{seed}',
                                 f'{suppressive_str}_surround')) if all(
                    string in file for string in supsur_strings)]
                print(sup_sur_files)

                if cell_index not in cell_ss.keys():
                    cell_ss[cell_index] = {}
                if f'{mei_norm:.1f}' not in cell_ss[cell_index].keys():
                    cell_ss[cell_index][f'{mei_norm:.1f}'] = {}
                for sup_sur_file in sup_sur_files:
                    print(sup_sur_file)
                    s_mei_norm = sup_sur_file.split('_')[3]
                    if (f'{s_mei_norm}' not in s_mei_norms) and (s_mei_norms is not None):
                        print(f'{s_mei_norm}', 'not in', s_mei_norms)
                        continue
                    print(sup_sur_file)

                    smei = LoggedSMEI(mei_dir=mei_dir,
                                      filename=filename,
                                      mei_file=mei_file,
                                      e_mei_norm_value=mei_norm,
                                      cell_name=cell_name,
                                      seed=seed,
                                      epoch=epoch,
                                      s_mei_norm_value=s_mei_norm,
                                      s_mei_file=sup_sur_file,
                                      suppressive=suppressive
                                      )
                    if f'{s_mei_norm}' not in cell_ss[cell_index][f'{mei_norm:.1f}'].keys():
                        cell_ss[cell_index][f'{mei_norm}'][f'{s_mei_norm}'] = {}
                    print(f'cell {cell_name} s_mei_norm {s_mei_norm} loaded')
                    cell_ss[cell_index][f'{mei_norm:.1f}'][f'{s_mei_norm}'][mask_cut] = smei
            else:
                print('directory', os.path.join(mei_dir, filename, f"cell_{cell_name}", mei_file, f'seed_{seed}',
                                          f'{suppressive_str}_surround'), 'does not exist')
    return cell_ss


def get_model_activations(model, input_frames, device='cuda', data_key=None):
    if not torch.is_tensor(input_frames):
        input_frames = torch.tensor(input_frames)
    input_frames = input_frames.to(device).double()
    activations = model(input_frames, data_key=data_key)
    return activations


def get_ensemble_activation(models, seeds, model_input, cell_index, device='cuda', data_key=None):
    outputs = []
    for seed in seeds:
        model = models[seed][0]
        output = get_model_activations(model, model_input, data_key=data_key, device=device)[:, cell_index].item()
        outputs.append(output)
    return np.mean(outputs)


def get_logged_array(dir, epoch, array_type="state"):
    print(f"getting {array_type} for epoch {epoch}")
    logs = f"{dir}/{array_type}/logs.pkl"

    with open(logs, "rb") as f:
        try:
            states = pickle.load(f)
        except Exception as e:
            print(f"Error loading logs from {logs}: {e}")
            return None
    if epoch < 0:
        print("returtning state for epoch", states["times"][epoch])
        print("dir", dir)

        return states["values"][epoch]
    if epoch not in states["times"]:
        print(f"Epoch {epoch} not recorded")
        return None
    else:
        state_index = states["times"].index(epoch)
        state = states["values"][state_index]
        return state

def save_mei_video(
    epoch,
    current_state,
    log_dir,
    mask_border=None,
    colormap="gray",
    prefix="mei",
    vmin=-1,
    vmax=1,
    fps=3
):
    Path(os.path.join(log_dir, "videos")).mkdir(exist_ok=True, parents=True)
    max_value = np.max(np.abs(np.array(current_state)))
    fig, ax = plt.subplots()
    plt.grid(False)
    if vmin is None:
        vmin = -1 * max_value
        vmax = max_value
    print(f"max value {prefix}: {max_value}")
    frames = []

    for t in range(current_state.shape[2]):
        ax.clear()

        # Extract frame at time `t` (shape: w x h)
        frame_data = current_state[0, 0, t]

        # Plot the frame
        ax.imshow(frame_data, vmin=vmin, vmax=vmax, cmap=colormap)
        plt.grid(False)

        # Convert the plot to an image array
        fig.canvas.draw()
        frame_img = np.array(fig.canvas.renderer.buffer_rgba())  # RGBA image
        frame_img = cv2.cvtColor(frame_img, cv2.COLOR_RGBA2BGR)  # Convert to BGR for OpenCV

        frames.append(frame_img)

    plt.close(fig)  # Close figure to free memory

    # Get video dimensions
    frame_height, frame_width, _ = frames[0].shape

    # Set up OpenCV video writer
    video_path = os.path.join(log_dir, "videos", f"{prefix}_e{epoch}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # MP4 codec
    video_writer = cv2.VideoWriter(video_path, fourcc, fps, (frame_width, frame_height))
    for frame in frames:
        video_writer.write(frame)

    video_writer.release()
    print(f"Saved video to {video_path}")