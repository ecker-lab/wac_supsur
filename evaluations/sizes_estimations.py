import numpy as np
from datasets.stas import get_cell_svd


def separate_cell_svds(sta, center=None, crop=True, crop_size=7):
    temporal_variances = np.var(sta, axis=0)
    if center is None:
        center = np.unravel_index(np.argmax(temporal_variances), sta.shape[1:])
    if crop:
        sta = sta[:, center[0] - crop_size:center[0] + crop_size, center[1] - crop_size:center[1] + crop_size]
    spatial_filter, temporal_filter = get_cell_svd(sta)
    temp_sign = get_filter_sign(temporal_filter)
    if temp_sign < 0:
        spatial_filter = spatial_filter * -1
        temporal_filter = temporal_filter * -1
    return sta, spatial_filter, temporal_filter, center


def get_filter_sign(f):
    max_value = np.max(f)
    min_value = np.min(f)
    if np.abs(min_value) > np.abs(max_value):
        return -1
    else:
        return 1
