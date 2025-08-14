import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from datasets.stas import get_cell_svd
import matplotlib.patches as patches
import matplotlib
import os
import random

from utils.global_functions import FIGURE_DIR


def get_all_cell_dict(cell_data):
    cells = {}
    for k, cell_dato in cell_data.items():
        cells[k] = list(range(len(cell_dato)))
    return cells



def plot_self_suppression(cell_data, colours, xlabel='% of remaining activation',
                          ylabel='% of remaining activation in L3', fig_size=5,
                          cells=None, title='Self suppression'):
    if cells is None:
        cells = get_all_cell_dict(cell_data)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for i, (k, cell_dato) in enumerate(cell_data.items()):
        plt.scatter([x[0][1] / x[0][0] for j, x in enumerate(cell_dato.values()) if j in cells[k]],
                    [x[1][1] / x[1][0] for j, x in enumerate(cell_dato.values()) if j in cells[k]],
                    color=colours[i], linewidth=1, s=30)

    plt.plot([0, 1], [0, 1], color='black', linestyle='--')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    sns.despine(offset=5)

    plt.title(title)
    plt.show()


def plot_cross_suppression(cell_data, colours, label, xlabel='% of remaining activation',
                           ylabel='% of remaining activation', fig_size=5,
                           cells=None, title='Cross suppression'
                           ):
    if cells is None:
        cells = get_all_cell_dict(cell_data)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.rcParams['lines.linewidth'] = 0.5
    plt.rcParams['font.size'] = 8
    for i, (k, cell_dato) in enumerate(cell_data.items()):
        plt.scatter([x[0][3] / x[0][2] for j, x in enumerate(cell_dato.values()) if j in cells[k]],
                    [x[1][3] / x[1][2] for j, x in enumerate(cell_dato.values()) if j in cells[k]],
                    color=colours[i], linewidth=1, s=10, label=label[i])
        plt.plot([0, 1], [0, 1], color='black', linestyle='--')
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend()
        plt.xlim(0, 1.1)
        plt.ylim(0, 1.1)
    sns.despine(offset=5)
    plt.title(title)
    plt.show()


def plot_cross_suppression_own_MEI(cell_data, colours, label, xlabel='% of remaining activation',
                                   ylabel='% of remaining activation', title='Cross suppression own MEI', cells=None):
    if cells is None:
        cells = get_all_cell_dict(cell_data)
    for i, (k, cell_dato) in enumerate(cell_data.items()):
        plt.scatter([x[0][4] / x[0][0] for j, x in enumerate(cell_dato.values()) if j in cells[k]],
                    [x[1][4] / x[1][0] for j, x in enumerate(cell_dato.values()) if j in cells[k]],
                    color=colours[i], linewidth=1, s=40, label=label[i])
        plt.plot([0, 1.5], [0, 1.5], color='black', linestyle='--')
        plt.xlim(0, 1.1)
        plt.ylim(0, 1.1)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
    plt.legend()
    plt.title(title)
    plt.show()


def plot_cross_suppression_own_vs_other_MEI(cell_data, colours, dict_index, label, xlabel='% of remaining activation',
                                            ylabel='% of remaining activation', title='Cross suppression own MEI',
                                            cells=None):
    if cells is None:
        cells = get_all_cell_dict(cell_data)
    for i, (k, cell_dato) in enumerate(cell_data.items()):
        plt.scatter([x[dict_index][4] / x[dict_index][0] for j, x in enumerate(cell_dato.values()) if j in cells[k]],
                    [x[dict_index][3] / x[dict_index][2] for j, x in enumerate(cell_dato.values()) if j in cells[k]],
                    color=colours[i], linewidth=1, s=40, label=label[i])
        # plt.scatter([x[0][4]/x[0][0] for x in cell_data_n_sm.values()], [x[1][4]/x[1][0] for x in cell_data_n_sm.values()], color=color2, label='sigme 0.5')
        plt.plot([0, 1.5], [0, 1.5], color='black', linestyle='--')
        plt.xlim(0, 1.1)
        plt.ylim(0, 1.1)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
    plt.legend()
    plt.title(title)
    plt.show()


def plot_self_vs_cross_suppression(cd, dict_index, color, xlabel='% of self remaining activation on L4 architecture',
                                   ylabel='% of cross remaining activation on L3 architecture',
                                   title='', labels='', cells=None,
                                   fig_size=1.7, save_file=None, min_value=-0.01,
                                   max_value=1.1):
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    if cells is None:
        cells = get_all_cell_dict(cd)

    kde_data = None
    for cell_data in cd:
        for i, (k, cell_dato) in enumerate(cell_data.items()):
            if dict_index is None:
                x_vals_0 = [1 - x[0][1] / x[0][0] for j, x in enumerate(cell_dato.values()) if j in cells[k]]
                y_vals_0 = [1 - x[0][3] / x[0][2] for j, x in enumerate(cell_dato.values()) if j in cells[k]]
                x_vals_1 = [1 - x[1][1] / x[1][0] for j, x in enumerate(cell_dato.values()) if j in cells[k]]
                y_vals_1 = [1 - x[1][3] / x[1][2] for j, x in enumerate(cell_dato.values()) if j in cells[k]]

                points = [(x, y, color[0]) for x, y in zip(x_vals_0, y_vals_0)] + \
                         [(x, y, color[1]) for x, y in zip(x_vals_1, y_vals_1)]
                random.shuffle(points)
                ax.scatter([x[0] for x in points], [x[1] for x in points], color=[x[2] for x in points], s=10, label='')

                print('self suppression 0', np.mean(x_vals_0), 'self suppression 1', np.mean(x_vals_1))
                print('self suppression std 0', np.std(x_vals_0), 'self suppression std 1', np.std(x_vals_1))

                print('cross suppression 0', np.mean(y_vals_0), 'cross suppression 1', np.mean(y_vals_1))
                print('cross suppression std 0', np.std(y_vals_0), 'cross suppression std 1', np.std(y_vals_1))
            else:
                x_vals = [1 - x[dict_index][1] / x[dict_index][0] for j, x in enumerate(cell_dato.values()) if
                          j in cells[k]]
                y_vals = [1 - x[dict_index][3] / x[dict_index][2] for j, x in enumerate(cell_dato.values()) if
                          j in cells[k]]
                ax.scatter(x_vals, y_vals, color=color[i], label=labels[i], s=10)

                # kde_data.append((y_vals, color[i], labels[i]))

        if kde_data:
            ax_kde = ax.inset_axes([1.05, 0, 0.2, 1], sharey=ax)  # [left, bottom, width, height]
            for y_vals, col, lab in kde_data:
                sns.kdeplot(y=y_vals, ax=ax_kde, fill=False, color=col, label=lab, linewidth=2)

            ax_kde.set_ylabel('')
            ax_kde.set_xticks([])
            ax_kde.spines['top'].set_visible(False)
            ax_kde.spines['right'].set_visible(False)
            ax_kde.spines['bottom'].set_visible(False)

    plt.plot([0, 1], [0, 1], color='black', linestyle='--')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xlim(min_value, max_value)
    plt.ylim(min_value, max_value)
    plt.legend()
    sns.despine(ax=ax, offset=5)
    if save_file is not None:
        plt.savefig(
            os.path.join(FIGURE_DIR, f'{save_file}.svg'),
            dpi=300, transparent=True, bbox_inches='tight')

    plt.title(f'Dict {dict_index}, {title}')
    plt.show()


def plot_self_vs_other_mei_fr(cell_data, colours, label, xlabel='other MEI fr', ylabel='own MEI fr',
                              cells=None, fig_size=1.7, save_file=None):
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    matplotlib.rcParams['svg.fonttype'] = 'none'
    if cells is None:
        cells = get_all_cell_dict(cell_data)
    points = []
    for dict_index in range(2):
        for k, cell_dato in cell_data.items():
            for j, x in enumerate(cell_dato.values()):
                if j in cells[k]:
                    x_val = x[dict_index][0]
                    y_val = x[dict_index][2]
                    points.append((y_val, x_val, colours[dict_index]))

    # Shuffle to randomly interleave colors
    random.shuffle(points)

    # Plot shuffled points
    for x_val, y_val, color in points:
        plt.scatter(x_val, y_val, edgecolor='none', color=color, linewidth=1, s=15, label=label)

    plt.plot([0, 7], [0, 7], color='black', linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    plt.ylim(-0.1, 7.5)
    plt.xlim(-0.1, 7.5)
    sns.despine(ax=ax, offset=5)

    if save_file is not None:
        plt.savefig(
            os.path.join(FIGURE_DIR, f'{save_file}.svg'),
            dpi=300, transparent=True, bbox_inches='tight')
    plt.show()


def plot_self_vs_cross_suppression_cell_type_hist(cell_data, dict_index, color,
                                                  labels='', cells1=None, cells2=None,
                                                  save_file=None, kde_data=None):
    if kde_data is None:
        kde_data = []
    fig, ax = plt.subplots(figsize=(1.2, 1.2))
    matplotlib.rcParams['svg.fonttype'] = 'none'
    for i, (k, cell_dato) in enumerate(cell_data.items()):
        if dict_index is None:
            y_vals_0 = [1 - x[0][3] / x[0][2] for j, x in enumerate(cell_dato.values()) if j in cells1[k]]
            y_vals_1 = [1 - x[1][3] / x[1][2] for j, x in enumerate(cell_dato.values()) if j in cells1[k]]

            y_vals_02 = [1 - x[0][3] / x[0][2] for j, x in enumerate(cell_dato.values()) if j in cells2[k]]
            y_vals_12 = [1 - x[1][3] / x[1][2] for j, x in enumerate(cell_dato.values()) if j in cells2[k]]

            kde_data.append((y_vals_0 + y_vals_1, color[0], labels[0]))
            kde_data.append((y_vals_02 + y_vals_12, color[1], labels[1]))

        for y_vals, col, lab in kde_data:
            sns.kdeplot(x=y_vals, ax=ax, fill=False, color=col, label=lab, linewidth=0.8)
            sns.kdeplot(x=y_vals, ax=ax, fill=True, alpha=0.5, color=col, label=lab, linewidth=0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.xlim(0, 1)
    plt.legend()
    if save_file is not None:
        plt.savefig(
            os.path.join(FIGURE_DIR, f'{save_file}.svg'),
            dpi=300, transparent=True, bbox_inches='tight')

    plt.show()
    return kde_data


def supression_histogram(cell_data, dict_index, colours, fig_size=5, save_file=None, labels=None, cells=None, title=''):
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.rcParams['lines.linewidth'] = 0.5
    plt.rcParams['font.size'] = 8
    s = []
    if cells is None:
        cells = get_all_cell_dict(cell_data)
    for k, cell_dato in cell_data.items():
        suppressions = [1 - x[dict_index][3] / x[dict_index][2] for j, x in enumerate(cell_dato.values()) if
                        j in cells[k]]
        s.append(suppressions)
    all_suppressions = s[0] + s[1]
    mean = np.mean(all_suppressions)
    print(mean)
    plt.hist(s, color=colours, stacked=True, bins=30, label=labels)
    sns.despine(offset=5)
    plt.tight_layout()
    plt.xlabel('Activation of MEI+surround/just MEI')
    plt.ylabel('# cells')
    plt.title(title)
    plt.xlim(0.0, 1.)
    plt.legend(['Retina 1', 'Retina 4'])
    if save_file is not None:
        plt.savefig(
            os.path.join(FIGURE_DIR, f'{save_file}.svg'),
            dpi=300, transparent=True, bbox_inches='tight')
    plt.show()
    return all_suppressions


def get_max_coordinate(mei):
    mei_temporal_profile = np.var(mei[0, 0], axis=0)
    max_coordinate = np.unravel_index(np.argmax(mei_temporal_profile), mei.shape[3:])
    return max_coordinate


def crop_mei(mei, crop_size=15, scale=False, max_coord=None):
    max_value = np.max(np.abs(mei))
    if max_coord is None:
        max_coord = np.argmax(np.abs(mei))
        max_coord = np.unravel_index(max_coord, shape=mei.shape)
    # print(max_coord)
    mei = mei[:, :, :, max_coord[-2] - crop_size:max_coord[-2] + crop_size,
          max_coord[-1] - crop_size:max_coord[-1] + crop_size]
    if scale:
        mei = mei / max_value
    return mei


def plot_cuts(mei, size=None, save_file=None):
    mei = crop_mei(mei.numpy())
    print(mei.shape)
    h, w = mei.shape[-2:]

    fig, ax = plt.subplots(2, 2, figsize=(6, 6))
    spat_filter, temp_filter = get_cell_svd(mei[0, 0])
    ax[0, 0].imshow(mei[0, 0, -6], cmap='gray', vmin=-1, vmax=1)
    ax[0, 1].plot(temp_filter, color='deepskyblue')
    ax[0, 1].plot([0, len(temp_filter)], [0, 0], color='black', linestyle='--')
    ax[0, 1].spines['top'].set_visible(False)
    ax[0, 1].spines['right'].set_visible(False)

    if size is not None:
        circle = patches.Circle((h // 2, w // 2), radius=size, color='red', fill=False)
        ax[0, 1].add_patch(circle)

    ax[1, 0].imshow(mei[0, 0, :, mei.shape[-2] // 2].T, cmap='gray', vmin=-1, vmax=1)
    ax[1, 1].imshow(mei[0, 0, :, :, mei.shape[-1] // 2].T, cmap='gray', vmin=-1, vmax=1)

    ax[0, 0].set_xticks([])
    ax[0, 0].set_yticks([])
    ax[1, 0].set_xticks([])
    ax[1, 0].set_yticks([])
    ax[0, 1].set_xticks([])
    ax[0, 1].set_yticks([])
    ax[1, 1].set_xticks([])
    ax[1, 1].set_yticks([])

    plt.savefig(
        os.path.join(FIGURE_DIR, f'{save_file}.svg'),
        dpi=300, transparent=True, bbox_inches='tight')
    plt.show()
    plt.imshow(spat_filter)
    plt.show()


def plot_supsu(mei, size=None, max_coordinate=None, save_file=None, plot_frame=6):
    mei = crop_mei(mei.numpy(), max_coord=max_coordinate)
    h, w = mei.shape[-2:]

    print(mei.shape)
    fig, ax = plt.subplots(1, 3, figsize=(2.7, 0.9))
    spat_filter, temp_filter = get_cell_svd(mei[0, 0])
    if temp_filter[np.argmax(np.abs(temp_filter))] < 0:
        spat_filter = -spat_filter

    # ax[0].imshow(spat_filter/np.max(np.abs(spat_filter)), cmap='gray', vmin=-1, vmax=1)
    ax[0].imshow(mei[0, 0, -plot_frame], cmap='gray', vmin=-1, vmax=1)

    ax[1].imshow(mei[0, 0, :, mei.shape[-2] // 2].T, cmap='gray', vmin=-1, vmax=1)
    ax[2].imshow(mei[0, 0, :, :, mei.shape[-1] // 2].T, cmap='gray', vmin=-1, vmax=1)
    if size is not None:
        circle = patches.Circle((h // 2, w // 2), radius=size, color='red', fill=False)
        ax[0].add_patch(circle)

    ax[0].set_xticks([])
    ax[0].set_yticks([])
    ax[1].set_xticks([])
    ax[1].set_yticks([])
    ax[2].set_xticks([])
    ax[2].set_yticks([])
    if save_file is not None:
        plt.savefig(
            os.path.join(FIGURE_DIR, f'{save_file}.svg'),
            dpi=300, transparent=True, bbox_inches='tight')
    plt.show()