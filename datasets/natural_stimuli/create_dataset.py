import numpy as np
import os
from tqdm import tqdm
from PIL import Image
import torch
import matplotlib.pyplot as plt

def crop_based_on_fixation(
    img, x_center, y_center, img_h, img_w, flip=False, padding=200
):
    x_center += padding
    y_center += padding
    if padding != 0:
        img = img[
              x_center - int(img_w / 2): x_center + int(img_w / 2),
              y_center - int(img_h / 2): y_center + int(img_h / 2),
              ]
    if flip:
        img = torch.fliplr(img)
    assert img.shape == (img_w, img_h)

    return img


def read_file(file):
    f = open(file)
    return f


def read_line(line):
    line = line.split(" ")
    img_index = int(line[0].split(".")[0])
    x_center = int(line[3])
    y_center = int(line[4])
    flipped = int(line[-1])
    return img_index, x_center, y_center, flipped


def get_img(img, directory, show=False):
    img = np.fromfile(os.path.join(directory, img), dtype=np.uint8)
    img = img.reshape((1000, 800))
    if show:
        plt.imshow(img)
        plt.show()
    return img

def save_subsampled_dataset(
    dataset_path, dataset_name, new_dataset_name, crop_size=200, resize_ratio=1 / 4
):
    """subsamples the dataset by resizing the images"""
    image_list = os.listdir(os.path.join(dataset_path, dataset_name))
    for image_name in tqdm(image_list):
        img = np.load(os.path.join(dataset_path, dataset_name, image_name))
        img = img[crop_size:-crop_size, crop_size:-crop_size]
        new_size = int(img.shape[1] * resize_ratio), int(img.shape[0] * resize_ratio)
        img = Image.fromarray((img * 255).astype(np.float32))
        img = img.resize(new_size, Image.LANCZOS)
        img = np.asarray(img)
        new_padding = int(crop_size * resize_ratio)
        padded = np.zeros(
            (img.shape[0] + new_padding * 2, img.shape[1] + new_padding * 2)
        )
        padded[new_padding:-new_padding, new_padding:-new_padding] = img
        np.save(os.path.join(dataset_path, new_dataset_name, image_name), padded)


def change_fixation_file_based_on_resizing_ratio(
    file_dir, fixation_file, new_fixation_file, resize_ratio
):
    """
    This function reads a fixation file, resizes the x and y coordinates based on the subsampling ratio
    that was applied to the images, and writes a new fixation file with the updated coordinates."""
    with open(os.path.join(file_dir, fixation_file), "r") as old_fixations:
        fixations = old_fixations.readlines()
    with open(os.path.join(file_dir, new_fixation_file), "w") as new_fixations:
        for line in tqdm(fixations):
            img_index, x_center, y_center, flipped = read_line(line)
            new_x_center = int(x_center * resize_ratio)
            new_y_center = int(y_center * resize_ratio)
            new_line = " ".join(
                [
                    str(img_index),
                    "0.0",
                    "11.8",
                    str(new_x_center),
                    str(new_y_center),
                    f"{flipped}\n",
                ]
            )
            new_fixations.write(new_line)
    new_fixations.close()


def save_unraw_images(directory, out_dir =None):
    for file in os.listdir(directory):
        img = get_img(file, directory, show=False)
        if out_dir is not None:
            np.save(os.path.join(out_dir, file[:-4]), img)




