
import numpy as np
import torch
from mei.optimization import MEI
from numpy.linalg import cholesky, inv

from datasets.stas import get_cell_svd
from evaluations.cell_type_methods import get_cell_type_size_dict, get_cell_type, get_cell_type_dict
from models.helper_functions import get_center_coordinates
from meis.preconditions import MultipleConditions
from utils.global_functions import get_cell_names
from scipy.optimize import minimize
import matplotlib.pyplot as plt

class ExcitingMEI(MEI):
    def __init__(
        self,
        model,
        cell_index,
        input_shape,
        learning_rate,
        device,
        optimizer,
        scheduler,
        precondition: list = None,
        postprocessing: list = None,
        seed=None,
        cell_name = None,
        initial_input=None,
        num_of_predictions: int = 1,
        init_variance=0.1,
        contrast=0.1,
        data_key=None
    ):
        self.model = model.to(device)
        self.seed = seed
        self.input_shape = input_shape
        self.data_key = data_key
        if num_of_predictions > 1:
            self.input_shape = (
                (self.input_shape[:-3])
                + (self.input_shape[-3] + num_of_predictions - 1,)
                + self.input_shape[-2:]
            )
        self.cell_index = cell_index

        self.contrast = contrast
        self.cell_name = cell_name if (cell_name is not None) else get_cell_names(
            retina_index=model.config_dict["retina_index"] if model.config_dict["retina_index"] is not None else int(data_key)-1,
            correlation_threshold=model.config_dict["oracle_correlation_threshold"],
            explained_variance_threshold=model.config_dict[
                "explainable_variance_threshold"
            ], config=model.config_dict['config']
        )[cell_index]
        self.device = device
        self.init_variance = init_variance
        initial_state = self.initialize(initial_input=initial_input).to(device)
        optimizer = optimizer(params=[initial_state], lr=learning_rate)
        self.scheduler = scheduler(optimizer=optimizer)
        initial_state.requires_grad_(True)

        self.precondition = MultipleConditions(precondition)
        self.postprocessing = MultipleConditions(postprocessing)

        super().__init__(
            initial=initial_state,
            func=self.objective,
            optimizer=optimizer,
            transform=self.transform,
            regularization=self.regularize,
            precondition=self.precondition,
            postprocessing=self.postprocessing,
            inhibitory=False,
            transparency=False
        )

    def objective(self, input):
        return torch.mean(self.model(input)[:, self.cell_index])


    def regularize(self, input, iteration):
        return torch.tensor([0]).to(self.device)

    def transform(self, input, iteration):
        return input

    def initialize(self, initial_input=None):
        torch.manual_seed(self.seed)
        if initial_input is None:
            dist = torch.distributions.Normal(0, self.init_variance)
            input = dist.sample(self.input_shape)
        else:
            input = initial_input
        return input.double()

    def freeze_model(self):
        self.model.eval()
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad_(False)

    def get_center_coordinates_and_size(self):
        return get_center_coordinates(self.model, self.cell_index, self.data_key)


class ExcitingEnsembleMEI(ExcitingMEI):
    def __init__(
        self,
        models,
        cell_index,
        input_shape,
        optimizer,
        scheduler,
        preconditions: list,
        postprocessing: list,
        learning_rate,
        device,
        cell_name = None,
        seed=None,
        initial_input=None,
        num_of_predictions=1,
        init_variance=0.1,
        contrast=0.1,
        data_key=None
    ):
        super().__init__(
            model=models[0],
            cell_index=cell_index,
            input_shape=input_shape,
            learning_rate=learning_rate,
            device=device,
            precondition=preconditions,
            postprocessing=postprocessing,
            seed=seed,
            initial_input=initial_input,
            optimizer=optimizer,
            scheduler=scheduler,
            num_of_predictions=num_of_predictions,
            init_variance=init_variance,
            contrast=contrast,
            data_key=data_key,
            cell_name=cell_name
        )
        self.model = [model.to(device) for model in models]

    def objective(self, input):
        activation = None
        for model in self.model:
            if activation is None:
                activation = torch.mean(model(input, data_key=self.data_key)[:, self.cell_index])
            else:
                activation = activation + torch.mean(model(input, data_key=self.data_key)[:, self.cell_index])

        return torch.div(activation, len(self.model))

    def freeze_model(self):
        for model in self.model:
            model.eval()
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(False)


class SuppressiveSurroundMEI(MEI):
    def __init__(
        self,
        model,
        cell_index,
        exciting_mei,
        preconditions,
        postprocessing,
        learning_rate,
        device,
        optimizer,
        input_shape,
        suppressive,
        data_key=None,
        cell_name=None,
        mei_area_estimation='gauss',
        mei_estimation_config=None,
    ):
        self.center = None
        self.envelope = None
        self.cell_type = None
        self.model = model
        self.data_key = data_key
        self.input_shape = input_shape
        self.objective_scalar = -1 if suppressive else 1

        self.cell_index = cell_index
        self.cell_name = cell_name if cell_name is not None else get_cell_names(
            retina_index=int(data_key)-1,
            correlation_threshold=self.model.config_dict[
                "oracle_correlation_threshold"
            ],
            explained_variance_threshold=self.model.config_dict[
                "explainable_variance_threshold"
            ], config=model.config_dict['config']
        )[cell_index]
        self.exciting_mei = exciting_mei.clone().cpu()
        self.estimate_mei_area(estimation=mei_area_estimation, estimation_config=mei_estimation_config)

        self.device = device
        surround = self.initialize().to(device)
        optimizer = optimizer(params=[surround], lr=learning_rate)
        surround.requires_grad_(True)

        self.precondition = MultipleConditions(preconditions)
        self.postprocessing = MultipleConditions(postprocessing)

        super().__init__(
            initial=surround,
            func=self.objective,
            optimizer=optimizer,
            transform=self.transform,
            regularization=self.regularize,
            precondition=self.precondition,
            postprocessing=self.postprocessing,
            transparency=False,
            inhibitory=False # The objective of the surround itself is negative, setting this to True would make it positive
        )

    def objective(self, input):
        return self.objective_scalar*torch.mean(
            self.model.double()(
                self.exciting_mei.to("cuda")
                + (1 - torch.tensor(self.envelope).to("cuda")) * input,
                data_key=self.data_key)[:, self.cell_index]
        )

    def transform(self, input, iteration):
        return input

    def initialize(self):
        input = torch.DoubleTensor(*self.input_shape).uniform_(-0.01, 0.01)
        return input

    def regularize(self, input, iteration):
        return torch.tensor([0]).to(self.device)

    def freeze_model(self):
        self.model.eval()
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad_(False)

    def estimate_mei_area(self, estimation='gauss', estimation_config=None):
        if estimation == 'gauss':
            self.envelope, self.center = get_mei_area(self.exciting_mei, estimation_config['mask_cutoff'])
        elif estimation == 'cell_type_size':
            cell_type = get_cell_type_size(self.cell_name, self.data_key)
            self.cell_type = cell_type
            self.envelope,  self.center = get_cell_type_mask(self.cell_name, self.data_key, self.exciting_mei,
                                                             estimation_config['scale'])
        else:
            raise NotImplementedError

    def check_mask_influcence_on_mei(self):
        mei_act = torch.mean(
            self.model.double()(
                self.exciting_mei.to("cuda"), data_key=self.data_key)[:, self.cell_index])
        masked_mei_activation = torch.mean(
            self.model.double()(
                self.exciting_mei.to("cuda")*torch.tensor(self.envelope).to('cuda'),
                data_key=self.data_key)[:, self.cell_index]
        )
        return mei_act, masked_mei_activation


class SuppressiveSurroundEnsembleMEI(SuppressiveSurroundMEI):
    def __init__(
        self,
        models,
        cell_index,
        input_shape,
        exciting_mei,
        optimizer,
        preconditions: list,
        postprocessing: list,
        learning_rate,
        device,
        suppressive,
        data_key=None,
        cell_name=None,
            mei_area_estimation='gauss',
            mei_estimation_config=None,


    ):
        super().__init__(
            model=models[0],
            cell_index=cell_index,
            learning_rate=learning_rate,
            exciting_mei=exciting_mei,
            device=device,
            input_shape=input_shape,
            preconditions=preconditions,
            postprocessing=postprocessing,
            optimizer=optimizer,
            suppressive=suppressive,
            data_key=data_key,
            cell_name=cell_name,
            mei_area_estimation=mei_area_estimation,
            mei_estimation_config=mei_estimation_config

        )
        self.model = [model.to(device) for model in models]

    def freeze_model(self):
        for model in self.model:
            model.eval()
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(False)

    def objective(self, input):
        activation = None
        for model in self.model:

            if activation is None:
                activation = self.objective_scalar * torch.mean(
                    model.double()(
                        self.exciting_mei.to("cuda")
                        + (1 - torch.tensor(self.envelope).to("cuda")) * input,
                        data_key=self.data_key)[:, self.cell_index]
                )
            else:
                activation = activation + self.objective_scalar * torch.mean(
                    model.double()(
                        self.exciting_mei.to("cuda")
                        + (1 - torch.tensor(self.envelope).to("cuda")) * input,
                    data_key=self.data_key)[:, self.cell_index]
                )
        return torch.div(activation, len(self.model))

    def check_mask_influcence_on_mei(self):
        mei_acts = 0
        masked_mei_acts = 0
        for model in self.model:
            mei_acts += torch.mean(
                model.double()(
                    self.exciting_mei.to("cuda"), data_key=self.data_key)[:, self.cell_index])
            masked_mei_acts += torch.mean(
                model.double()(
                    self.exciting_mei.to("cuda")*torch.tensor(self.envelope).to('cuda'),
                    data_key=self.data_key)[:, self.cell_index]
            )
        masked_mei_acts /= len(self.model)
        mei_acts /= len(self.model)
        return mei_acts, masked_mei_acts


def optimize(mei, stopper, tracker, save_tracks_interval=50):
    mei.freeze_model()

    while True:
        current_state = mei.step()
        stop, output = stopper(current_state)

        current_state.stopper_output = output
        tracker.track(current_state)
        if (mei.i_iteration % save_tracks_interval) == 0:
            tracker.save_tracks(current_state=current_state)
        if stop:
            tracker.save_tracks(current_state=current_state, end=True)
            break
    return current_state.evaluation, current_state.post_processed_input


def gauss2d(vx, vy, mu, cov):
    input_shape = vx.shape
    mu_x, mu_y = mu
    v = np.stack([vx.ravel() - mu_x, vy.ravel() - mu_y])
    cinv = inv(cholesky(cov))
    y = cinv @ v
    g = np.exp(-0.5 * (y * y).sum(axis=0))
    return g.reshape(input_shape)


def fit_gaussian(img):
    vx, vy = np.meshgrid(np.arange(img.shape[1]), np.arange(img.shape[0]))
    rect = (img - img.mean()) ** 2
    pdf = rect / rect.sum()
    mu_x = (vx * pdf).sum()
    mu_y = (vy * pdf).sum()

    cov_xy = (vx * vy * pdf).sum() - mu_x * mu_y
    cov_xx = (vx**2 * pdf).sum() - mu_x**2
    cov_yy = (vy**2 * pdf).sum() - mu_y**2

    cov = np.array([[cov_xx, cov_xy], [cov_xy, cov_yy]])

    g = gauss2d(vx, vy, (mu_x, mu_y), cov)
    mu = (mu_x, mu_y)
    return mu, cov, np.sqrt(g.reshape(img.shape))

def get_filter_sign(f):
    max_value = np.max(f)
    min_value = np.min(f)
    if np.abs(min_value) > np.abs(max_value):
        return -1
    else:
        return 1

def separate_cell_svds(sta, center=None, crop=True, crop_size=10):
    print('sta', sta.shape)
    temporal_variances = np.var(sta, axis=0)
    if center is None:
        center = np.unravel_index(np.argmax(temporal_variances), sta.shape[1:])
    if crop:
        sta = sta[:, center[0]-crop_size:center[0]+crop_size, center[1]-crop_size:center[1]+crop_size]
#     print(sta.shape)
    spatial_filter, temporal_filter = get_cell_svd(sta)
    temp_sign = get_filter_sign(temporal_filter)
    if temp_sign < 0:
        spatial_filter = spatial_filter * -1
        temporal_filter = temporal_filter * -1
    return sta, spatial_filter, temporal_filter, center


def dog_model(x, y, p):
    A1, x1, y1, sigma1x, sigma1y, A2, sigma2x, sigma2y = p
    gauss1 = A1 * np.exp(-((x - x1)**2 / (2 * sigma1x**2 + 1e-12) + (y - y1)**2 / (2 * sigma1y**2 + 1e-12)))
    gauss2 = A2 * np.exp(-((x - x1)**2 / (2 * sigma2x**2 + 1e-12) + (y - y1)**2 / (2 * sigma2y**2 + 1e-12)))
    gauss = gauss1.ravel() - gauss2.ravel()
    return gauss


def cost_function(p, x, y, data):
    model = dog_model(x, y, p)
    res = np.sum((model.ravel() - data.ravel()) ** 2)
    return res


def get_mu_and_sigma(popt):
    A1, x1, y1, sigmax1, sigmay1, A2, sigmax2, sigmay2 = popt.x
    mu = np.array([x1, y1])
    cov = np.array([[np.sqrt(sigmax1**2+sigmax2**2), 0], [0,np.sqrt(sigmay1**2+sigmay2**2)]])
    return mu, cov,


def fit_dog(mei):
    mei, spat_filter, temp_filter, center = separate_cell_svds(mei, crop=False)
    x = np.arange(spat_filter.shape[0])
    y = np.arange(spat_filter.shape[1])
    x, y = np.meshgrid(x, y)

    sign = get_filter_sign(spat_filter)
    bounds = [(0, np.inf) if (sign > 0) else (-np.inf, 0),  # Bound for A1
              (0, 80),  # No bound for mu_x
              (0, 90),  # No bound for mu_y
              (0, None),  # Bound for sigma1x, ensuring it's positive
              (0, None),  # Bound for sigma1y
              (0, np.inf) if (sign > 0) else (-np.inf, 0),  # Bound for A2
              (0, None),  # Bound for sigma2x
              (0, None)]  # Bound for sigma2y

    initial_guess = [sign*1.5, int(center[0]), int(center[1]), 1.1, 1.1, sign*0.2, 2, 2]
    popt = minimize(cost_function, initial_guess,method='L-BFGS-B', args=(x, y,
                                                                           spat_filter), bounds=bounds,
                    options={'eps': 10e-6, 'ftol':1e-6})
    mu, cov = get_mu_and_sigma(popt)
    gaussian = gauss2d(x.transpose(), y.transpose(), mu, cov)
    plt.imshow(gaussian, cmap='gray', vmin=-1*np.max(np.abs(gaussian)), vmax=np.max(np.abs(gaussian)))
    return mu, cov, gaussian


def get_mei_area(initial_state, mask_cutoff, ret_cov=False):
    initial_state2d = (
        np.sum(np.abs(np.array(initial_state[0, 0])), axis=0) / initial_state.shape[2]
    )
    mu, cov, gaussian = fit_gaussian(initial_state2d)
    mask = gaussian
    mask = np.where(mask > mask_cutoff, 1, mask/mask_cutoff)
    mask = np.array(mask)
    if ret_cov:
        return mask, mu, cov
    return mask, mu

def get_cell_type_size(cell_name, retina):
    cell_type_dict = get_cell_type_dict([retina])
    cell_type_size_dict = get_cell_type_size_dict()
    cell_type = get_cell_type(cell_index=cell_name, retina=retina, cell_type_dict=cell_type_dict)
    if cell_type is None:
        return None, None
    return cell_type_size_dict[cell_type], cell_type

def get_area_within_radius(array, radius, center):
    y, x = np.ogrid[:array.shape[0], :array.shape[1]]
    distance = np.sqrt((x - center[1])**2 + (y - center[0])**2)
    mask = distance <= radius
    array[mask] = 1
    return array

def get_cell_type_mask(cell_name, retina, mei, scale=1):
    size, cell_type = get_cell_type_size(cell_name, retina)

    mu, _, _ = fit_dog(mei.numpy()[0,0])
    mask = np.zeros(mei.shape[-2:])
    if size is None:
        return np.ones(mask.shape), mu
    if cell_type == 'm':
        default_scale = 3
    else:
        default_scale = 2.25
    mask = get_area_within_radius(mask, scale*default_scale*size, mu)
    return mask, mu



