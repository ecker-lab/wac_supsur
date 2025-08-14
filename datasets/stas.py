import math
import pickle
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluations.model_reach import get_model_overall_spatial_reach

from utils.global_functions import (
    get_exclude_cells_based_on_correlation_threshold,
    get_exclude_cells_based_on_explainable_variance_threshold,
    PROJECT_DIR,
    global_config,
)

def get_filter_sign(f):
    max_value = np.max(f)
    min_value = np.min(f)
    if np.abs(min_value) > np.abs(max_value):
        return -1
    else:
        return 1

def get_receptive_field_center(retina_index, cell_index, crop, all_rf_fields=None, data_dir=f"{PROJECT_DIR}/",
                               config=None, subsample=1, flip_sta=False):
    if isinstance(retina_index, int):
        retina_index = f"0{retina_index + 1}"
    if config is None:
        config = global_config
    if ('sta_file' in config.keys()) and ('gt' in config['sta_file']):
        sta_file = config['sta_file']
        with open(f'{data_dir}/{config["data_type"]}_data/{sta_file}/retina_{retina_index}/cell_{cell_index}', 'rb') as file:
            gt_config = pickle.load(file)
        locations = gt_config['max_coordinate']
        locations = locations[0]-35, locations[1]-55
        if sta_file.startswith('wn'):
            locations = locations[0], locations[1]
        print(locations)
        return locations

    if all_rf_fields is None:
        if ("sta_file" not in config.keys()) or ('NC' in config['sta_file']):
            cell_file = f"cell_data_{retina_index}_WN_stas_cell_{cell_index}.npy"
            all_rf_fields = np.load(
                f'{data_dir}/{config["data_type"]}_data/stas/{cell_file}'
            )

        else:
            cell_file = create_cell_file_from_config_version(
                config["sta_file"], cell_index=cell_index, retina_index=retina_index
            )
            all_rf_fields = np.load(
                f'{data_dir}/{config["data_type"]}_data/stas/{cell_file}'
            )
    cell_rf = all_rf_fields
    if flip_sta:
        cell_rf = np.flip(cell_rf, axis=1)

    if sum(crop) > 0:
        num_of_imgs, h, w = cell_rf.shape
        cell_rf = cell_rf[
            :, crop[0] : h - crop[1] : subsample, crop[2] : w - crop[3] : subsample
        ]

    else:
        # TODO: Cannot subsample if not cropping
        print("Currently cannot subsample if not cropping")
    temporal_variances = np.var(cell_rf, axis=0)
    rf_center = np.unravel_index(
        np.argmax(temporal_variances), (cell_rf.shape[1], cell_rf.shape[2])
    )
    return rf_center


def get_rf_center_grid(retina_index, crop, data_dir=f"{PROJECT_DIR}/", correlation_threshold=None,
                       explainable_varinace_threshold=None, config=None, subsample=1, exclude_cells=True,
                       flip_sta=False):
    if isinstance(retina_index, int):
        retina_index = f"0{retina_index+1}"
    if explainable_varinace_threshold is None:
        explainable_varinace_threshold = 0
    if correlation_threshold is None:
        correlation_threshold = 0
    if config is None:
        config = global_config
    if correlation_threshold is not None:
        excluded_cells = get_exclude_cells_based_on_correlation_threshold(
            retina_index, config, correlation_threshold
        )
    else:
        excluded_cells = []
    if explainable_varinace_threshold is not None:
        excluded_cells += get_exclude_cells_based_on_explainable_variance_threshold(
            retina_index, config=config, threshold=explainable_varinace_threshold
        )
    more_excluded_cells = []
    if exclude_cells:
        more_excluded_cells = config["exclude_cells"][retina_index]
    excluded_cells = list(set(excluded_cells + more_excluded_cells))
    if len(excluded_cells) == 0:
        excluded_cells = config["exclude_cells"][retina_index]
    cell = 0
    all_centers = np.zeros(
        (
            config["cell_numbers"][retina_index]
            - len(excluded_cells),
            2,
        )
    )
    print('flipping sta') if flip_sta else print('not flipping sta')

    for cell_index in range(config["cell_numbers"][retina_index]):
        if cell_index not in excluded_cells:
            rf_center = get_receptive_field_center(retina_index, cell_index, crop, all_rf_fields=None,
                                                   data_dir=data_dir, config=config, subsample=subsample,
                                                   flip_sta=flip_sta)
            all_centers[cell] = rf_center
            cell += 1
    return all_centers


def crop_cell_rf(whole_image, rf_size, rf_center, img_h=150, img_w=200):
    image = whole_image[
        :,
        (rf_center[0] - min(rf_size[0] // 2, rf_center[0])) : (
            rf_center[0]
            + min((rf_size[0] // 2) + (rf_size[0] % 2), img_h - rf_center[0])
        ),
        (rf_center[1] - min(rf_size[1] // 2, rf_center[1])) : (
            rf_center[1]
            + min((rf_size[1] // 2) + (rf_size[1] % 2), img_w - rf_center[1])
        ),
    ]

    left = rf_center[0] - math.floor(rf_size[0] / 2)
    right = img_h - (rf_center[0] + math.ceil(rf_size[0] / 2))
    top = rf_center[1] - math.floor(rf_size[1] / 2)
    bottom = img_w - (rf_center[1] + math.ceil(rf_size[1] / 2))

    new_img = np.zeros((whole_image.shape[0],) + rf_size)
    if left < 0:
        if top < 0:
            new_img[:, -1 * left :, -1 * top :] = image
        elif bottom < 0:
            new_img[:, -1 * left :, :bottom] = image
        else:
            new_img[:, -1 * left :, :] = image
    elif right < 0:
        if top < 0:
            new_img[:, :right, -1 * top :] = image
        elif bottom < 0:
            new_img[:, :right, :bottom] = image
        else:
            new_img[:, :right, :] = image
    elif top < 0:
        new_img[:, :, -1 * top :] = image
    elif bottom < 0:
        new_img[:, :, :bottom] = image

    else:
        new_img = image
    return new_img


def get_rf_size(rf_center, half_rf_size, img_h=150, img_w=200):
    return (rf_center[0] + min(half_rf_size, img_h - rf_center[0])) - (
        rf_center[0] - min(half_rf_size, rf_center[0])
    ), (rf_center[1] + min(half_rf_size, img_w - rf_center[1])) - (
        rf_center[1] - min(half_rf_size, rf_center[1])
    )


def recalculate_positions_after_convs(
    all_centers: np.ndarray, kernel_sizes: list, img_h=50, img_w=60, plot=False
):
    """

    :param all_centers: array of shape nx2
    :param kernel_sizes: list of tuples representing sizes of the convolutional kernels
                         TODO: Currently have to be squared
    :param img_h: height of the input
    :param img_w: height of the output
    :param plot: whether to plot the new coordinates
    :return: array of shape nx2 with coordinates after convolution
    """
    # expects kernel to be square shaped
    new_centers = None
    for kernel in kernel_sizes:
        # assert (kernel[1] % 2) == 1 and (kernel[2] % 2 == 1)
        assert kernel[1] == kernel[2]
        new_centers = np.zeros(all_centers.shape)
        subtract = math.floor(kernel[1] / 2)
        output_shape = img_h - 2 * subtract, img_w - 2 * subtract
        for center in range(all_centers.shape[0]):
            current_center_x, current_center_y = all_centers[center]
            new_x_coord = (
                max(0, current_center_x - subtract)
                if current_center_x < img_h / 2
                else min(current_center_x - subtract, output_shape[0])
            )
            new_y_coord = (
                max(0, current_center_y - subtract)
                if current_center_y < img_w / 2
                else min(current_center_y - subtract, output_shape[1])
            )
            new_centers[center] = new_x_coord, new_y_coord
        img_h, img_w = output_shape
        all_centers = new_centers
    if plot:
        fig, ax = plt.subplots(2, sharex="col", sharey="col")
        ax[0].imshow(np.zeros((img_h, img_w)).T)
        ax[0].scatter(*all_centers.T)
        ax[1].imshow(np.zeros(output_shape).T)
        ax[1].scatter(*new_centers.T)
        plt.show()
    return np.asarray(new_centers)


def calculate_position_before_convs(
    model_config,
    center,
    feature_h=None,
    feature_w=None,
    img_h=None,
    img_w=None,
    plot=False,
):
    reach = int(get_model_overall_spatial_reach(model_config) / 2)
    new_center_x = center[0] + reach
    new_center_y = center[1] + reach

    if plot:
        fig, ax = plt.subplots(2, sharex="col", sharey="col")
        ax[0].imshow(np.zeros((img_h, img_w)).T)
        ax[0].scatter(center[1], center[0])
        ax[1].imshow(np.zeros((feature_h, feature_w)).T)
        ax[1].scatter(new_center_y, new_center_x)
        plt.show()
    return (int(new_center_x), int(new_center_y)), reach * 2 + 1


def unnormalize_source_grid(coordinates, core_output_shape):
    x_shape = core_output_shape[-1]
    y_shape = core_output_shape[-2]

    coordinates[0] *= x_shape / 2
    coordinates[1] *= y_shape / 2

    coordinates[0] += x_shape / 2
    coordinates[1] += y_shape / 2

    return coordinates


def normalize_source_grid(source_grid, core_output_shape):
    x_shape = core_output_shape[0]
    y_shape = core_output_shape[1]
    source_grid[:, 0] -= x_shape / 2
    source_grid[:, 1] -= y_shape / 2

    source_grid[:, 0] /= x_shape / 2
    source_grid[:, 1] /= y_shape / 2

    return source_grid


def get_cell_sta(cell_file, data_dir, rf_size, h=150, w=200, flip_sta=False):
    cell_rf = np.load(f"{data_dir}/{cell_file}")
    if flip_sta:
        cell_rf = np.flip(cell_rf, axis=1).copy()
    temporal_variances = np.var(cell_rf, axis=0)
    max_coordinate = np.unravel_index(np.argmax(temporal_variances), shape=temporal_variances.shape)
    cell_rf = cell_rf[cell_rf.shape[0] - rf_size[0]:, :, :]
    images = crop_cell_rf(cell_rf, rf_size[1:], max_coordinate, img_w=w, img_h=h)
    if (images.shape[1] < rf_size[1]) or (images.shape[2] < rf_size[2]):
        raise ValueError(f'For cell with STA in file {cell_file} the STA center was either not found or is too close '
                         f'to the edge of the image for filter size {rf_size}')
    return images, max_coordinate


def separate_time_space_sta(sta):
    t, h, w = sta.shape
    temporal_variances = np.var(sta, axis=0)
    max_coordinate = np.unravel_index(np.argmax(temporal_variances), (h, w))
    time_pos = np.argmax(np.abs(sta[:, max_coordinate[0], max_coordinate[1]]))
    mis = sta[time_pos, max_coordinate[0], max_coordinate[1]]

    spat_filter = np.sign(mis) * sta[time_pos]
    spat_filter /= np.linalg.norm(spat_filter)

    temp_filter = sta[:, max_coordinate[0], max_coordinate[1]]
    temp_filter /= np.linalg.norm(temp_filter)
    return spat_filter, temp_filter


def get_cell_svd(sta):
    t, h, w = sta.shape
    sta = sta.reshape(sta.shape[0], -1)
    temp, s, spat = np.linalg.svd(sta)
    temp = temp[:, 0]
    spat = spat[0]
    spat = spat.reshape((h, w))
    return spat, temp


def create_cell_file_from_config_version(original_file, cell_index, retina_index:str):
    if 'gt' in original_file:
        new_file = original_file
    else:
        new_file = original_file.replace("01", retina_index)
        new_file = f"{new_file}_{cell_index}.npy"
    return new_file

def crop_around_receptive_field(max_coordinate, images, rf_size, h, w):
    assert max_coordinate is not None
    if len(images.shape) == 4:
        images = torch.permute(images, (-2, -1, 0, 1))
        images = images[
            max_coordinate[0]
            - min(rf_size[0] // 2, max_coordinate[0]) : max_coordinate[0]
            + min(rf_size[0] // 2 + rf_size[0] % 2, h - max_coordinate[0]),
            max_coordinate[1]
            - min(rf_size[1] // 2, max_coordinate[1]) : max_coordinate[1]
            + min(rf_size[1] // 2 + rf_size[1] % 2, w - max_coordinate[1]),
        ]
        images = torch.permute(images, (-2, -1, 0, 1))
    elif len(images.shape) == 5:
        images = images[
            :,
            :,
            :,
            max_coordinate[0]
            - min(rf_size[0] // 2, max_coordinate[0]) : max_coordinate[0]
            + min(rf_size[0] // 2 + rf_size[0] % 2, h - max_coordinate[0]),
            max_coordinate[1]
            - min(rf_size[1] // 2, max_coordinate[1]) : max_coordinate[1]
            + min(rf_size[1] // 2 + rf_size[1] % 2, w - max_coordinate[1]),
        ]
    return images

def visualize_weights(
    weights,
    ax,
    vmin=-1.0,
    vmax=1.0,
    weight_index=2,
    max_coordinate=None,
    mask_border=None,
    cmap="gray",
):
    frames = []
    for i in range(weights.shape[weight_index]):
        if weight_index == 2:
            frames.append([ax.imshow(weights[:, :, i], cmap=cmap, animated=True)])
        else:
            if (max_coordinate is None) and (mask_border is None):
                frames.append(
                    [
                        ax.imshow(
                            weights[i, :, :],
                            cmap=cmap,
                            animated=True,
                            vmin=vmin,
                            vmax=vmax,
                        )
                    ]
                )
            elif mask_border is None:
                frames.append(
                    [
                        ax.imshow(
                            weights[i, :, :],
                            cmap=cmap,
                            animated=True,
                            vmin=vmin,
                            vmax=vmax,
                        ),
                        ax.scatter(
                            [max_coordinate[1]], [max_coordinate[0]], color="lime"
                        ),
                    ]
                )
            else:
                frames.append(
                    [
                        ax.imshow(
                            weights[i, :, :],
                            cmap=cmap,
                            animated=True,
                            vmin=vmin,
                            vmax=vmax,
                        ),
                        ax.scatter(
                            np.where(mask_border != 0)[1],
                            np.where(mask_border != 0)[0],
                            color="lime",
                            s=10,
                        ),
                    ]
                )
    return frames
