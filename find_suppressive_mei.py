import argparse
import json
import os
import random

import torch
import yaml
from torch import optim

import wandb
from evaluations.model_reach import get_model_temp_reach
from meis.objectives import EvaluationObjective, PostProcessedInputObjective
from models.helper_functions import get_model_and_dataloader_based_on_setting
from meis.MEI import (SuppressiveSurroundEnsembleMEI,
                      optimize)
from meis.postprocessing import PNormConstraintAndClip
from meis.preconditions import GaussianBlur3d
from meis.stoppers import ActivationIncrease
from meis.tracking import (GradientObjective, SuppressiveLoggingTracker, WholeMeiObjective, MaskedSurroundObjective)
from meis.visualizer import get_logged_array
from utils.global_functions import (get_cell_names, PROJECT_DIR,
                                    DATA_DIR)


parser = argparse.ArgumentParser()

# === Basic configuration ===
parser.add_argument("--cell_index", default='0',
                    help="Index of the target cell to optimize. Use 'None' for all sequentially.")
parser.add_argument("--optimizer", default="SGD", type=str)

# === Exciting MEI parameters used to retrieve the MEI ===
parser.add_argument('--e_mei_norm', default='2', type=str, help="Norm used for contrast of exciting MEI (as string for float conversion).")
parser.add_argument('--e_mei_lr', default=3, type=float, help="Learning rate used during exciting MEI optimization.")
parser.add_argument('--e_mei_np', default=1, type=int, help="Number of predictions used during exciting MEI optimization.")
parser.add_argument('--e_mei_iv', default=0.25, type=float, help="Initial variance used during exciting MEI generation.")
parser.add_argument('--e_mei_seed', default='None', type=str, help="Seeds used for exciting MEI. Space-separated string or 'None' to use config seeds.")

# === Suppressive surround config ===
parser.add_argument("--norm_scaler", default=3.5, type=float, help="Scaling factor applied to e_mei_norm to get suppressive surround norm.")
parser.add_argument("--init_variance", default=0.01, type=float, help="Variance for initializing the suppressive surround.")
parser.add_argument("--lr", default=3, type=float, help="Learning rate that to use suppressive surround optimization.")
parser.add_argument("--e_mei_hash", default="paper", type=str, help="Identifier hash for exciting MEI settings.")
parser.add_argument('--mask_cutoff', default=0.45, type=float, help="Threshold for creating spatial mask for suppressive surround.")
parser.add_argument('--suppressive', default=1, type=int, help="Whether the surround should be suppressive (1) or exciting (0).")
parser.add_argument('--flip_mei', default=0, type=int)
parser.add_argument('--mei_size_estimation', default='cell_type_size', type=str,
                    help="Method to estimate MEI area: 'cell_type_size' or 'gauss'.")
parser.add_argument('--mei_size_estimation_scaler', default=1.25, type=float,
                    help="Scaling factor for cell-type-based MEI area estimation.")
parser.add_argument('--new_mei_norm', default=-1, type=float)

# === Postprocessing & smoothing ===
parser.add_argument('--postprocessing', default='pnorm', type=str, help="Postprocessing method to use. Default is 'pnorm'.")
parser.add_argument('--sigma', default=0.5, type=float, help="Sigma for Gaussian blur precondition in spatial dimensions.")

# === I/O paths and dataset selection ===
parser.add_argument('--log_dir', default=DATA_DIR, type=str)
parser.add_argument('--data_type', default='marmoset', type=str)
parser.add_argument('--data_key', default='04', type=str)
parser.add_argument('--mei_dir', default='None')
parser.add_argument('--data_dir', default=DATA_DIR)

# === Model config ===
parser.add_argument('--model_config_name', default='test_cnn', type=str,
                    help="Name of model(s) config file (JSON, without extension) on which optimization is done.")

if torch.cuda.is_available():
    device = 'cuda'
else:
    device = 'cpu'

if __name__ == "__main__":
    args = parser.parse_args()
    if args.data_key == 'None':
        data_key = None
    else:
        data_key = args.data_key
    cell_index = args.cell_index
    if cell_index == "None":
        cells = list(range(0, 80))
    else:
        cells = [int(cell_index)]

    epoch = -1
    suppressive = args.suppressive == 1
    if suppressive:
        suppressive_str = 'suppressive'
    else:
        suppressive_str = 'exciting'

    e_hash = args.e_mei_hash
    e_init_variance = args.e_mei_iv
    e_np = args.e_mei_np
    e_lr = args.e_mei_lr
    e_norm_value = args.e_mei_norm
    e_norm_value_float = float(e_norm_value)

    mei_seed = 18
    random.seed(mei_seed)
    suppress = True

    lr = args.lr
    sigma = args.sigma
    sigma_temp = 0.001

    mask_cutoff = args.mask_cutoff
    data_type = args.data_type
    nums_of_predictions = e_np
    norm_scaler = args.norm_scaler
    log_dir = args.log_dir
    new_mei_norm = args.new_mei_norm
    mei_size_estimation = args.mei_size_estimation
    mei_size_estimation_scaler = args.mei_size_estimation_scaler

    if mei_size_estimation == 'gauss':
        estimation_config = {'mask_cutoff': mask_cutoff}
        mei_size_estimation_str = 'g'
    elif mei_size_estimation == 'cell_type_size':
        estimation_config = {'scale': mei_size_estimation_scaler}
        mei_size_estimation_str = f'cts_{mei_size_estimation_scaler:.2f}' if mei_size_estimation_scaler > 1.0 else 'cts'
        print('mei size estimator str', mei_size_estimation_str)
    else:
        raise ValueError('mei_size_estimation must be "gauss" or "cell_type_size"')

    fixation_file = ''

    data_dir = args.data_dir
    if data_dir == 'None':
        data_dir = None

    models_config_name = args.model_config_name
    with open(f'{PROJECT_DIR}/configs/{models_config_name}.json', 'rb') as f:
        models_config = json.load(f)

    mei_dir_name = models_config['mei_dir_prefix']
    filenames = models_config['filenames']
    directory_prefix = models_config['directory_prefix']
    config_dict_file = models_config['config_dict_file']
    setting = models_config['setting']
    retina_index = models_config['retina_index']
    mei_dir_str = setting
    model_seeds = models_config['seeds']
    if args.e_mei_seed == 'None':
        seed = model_seeds
    else:
        seed = [int(x) for x in args.e_mei_seed.split(' ')]

    assert len(filenames) == len(model_seeds)
    mei_dir = f'{log_dir}/meis/data/marmoset/retina{"None" if retina_index == "all" else retina_index}/{mei_dir_name}_{data_key}/'
    fn = models_config['model_fn']
    with open(f'{PROJECT_DIR}/configs/{config_dict_file}.yaml', 'rb') as config_file:
        config_dict = yaml.unsafe_load(config_file)

    model_dir = f'/{data_dir}/models/{directory_prefix}_ev_0.15_cnn/{data_type}/retina{retina_index}/cell_None/'
    directory = f"{log_dir}/models/{directory_prefix}_ev_0.15_cnn/{data_type}/retina{retina_index}/cell_None/"

    model = []
    for filename, s in zip(filenames, model_seeds):
        _, m, _ = get_model_and_dataloader_based_on_setting(
                                                            directory=directory,
                                                            filename=filename,
                                                            model_fn=fn,
                                                            device=device,
                                                            data_dir=data_dir,
                                                            performance='validation',
                                                            seed=s,
                                                            data_type=data_type,
                                                            config_dict=config_dict,
                                                            fixation_file=fixation_file, # the fixation file is actually not necessary
                                                            stimulus_seed=0,
                                                            get_dataloader=False,
                                                            combined=True if setting == 'combined' else False,
                                                            )
        model.append(m)
    for cell_index in cells:
        for norm_scaler in [norm_scaler]:
            for key in [data_key]:
                norm_value = e_norm_value_float*norm_scaler
                # The directory from which to load the MEI is either pieced together
                # based on the provided MEI optimization information or is taken from the
                # mei_dir argument if not 'None'
                if args.mei_dir == 'None':
                    mei_settings = f'{e_hash}_lr_{e_lr}_norm_{e_norm_value}_np_{nums_of_predictions}_iv_{e_init_variance}_r{data_key}/seed_{"_".join([str(x) for x in seed])}/'
                else:
                    mei_settings = args.mei_dir

                post_processing_dict = {"p": 2, "norm_value": norm_value}
                pps = [(PNormConstraintAndClip, post_processing_dict)]
                if new_mei_norm > 0:
                    dir_prefix = f'nm_{new_mei_norm}_'
                else:
                    dir_prefix = ''
                sup_sur_dir = f'{dir_prefix}lr_{lr}_norm_{norm_value}_iv_{e_init_variance}_area_{mei_size_estimation_str}_s_{sigma}/'


                if args.optimizer == "SGD":
                    optimizer = torch.optim.SGD
                else:
                    optimizer = torch.optim.Adam

                cell_name = get_cell_names(
                    retina_index=data_key,
                    correlation_threshold=0,
                    explained_variance_threshold=0.15, config=model[0].config_dict['config']
                )[cell_index]

                scheduler = optim.lr_scheduler.ReduceLROnPlateau

                mei = get_logged_array(
                    os.path.join(mei_dir, f"cell_{cell_name}", mei_settings), epoch=epoch
                )
                if args.flip_mei == 1:
                    mei = torch.flip(mei, dims=[-2])
                if new_mei_norm > 0:
                    mei = mei/torch.linalg.norm(mei)*new_mei_norm
                preconditions = [(GaussianBlur3d, dict(sigma=sigma, sigma_temp=sigma_temp))]
                postprocessing = []
                if suppressive:
                    s_str = 's'
                else:
                    s_str = 'se'
                wandb.init(
                    config={
                        "model_name": f'{mei_dir_name}_{data_key}',
                        "filenames": filenames,
                        "cell": cell_index,
                        "cell_name": cell_name,
                        "lr": lr,
                        "optimizer": optimizer,
                        "sigma": sigma,
                        "sigma_temp": sigma_temp,
                        "seed": seed,
                        "model_seed": model_seeds,
                        'setting': setting,
                        'norm_value': norm_value,
                        'mei_settings': mei_settings,
                        'mei_size_estimation': mei_size_estimation,
                        'estimation_config': estimation_config,
                        'norm_scaler': norm_scaler,
                        'e_mei_norm': e_norm_value_float,
                        'e_mei_iv': e_init_variance,
                        'e_mei_num_of_predictions': e_np,
                        'num_of_predictions': nums_of_predictions,
                        'e_lr': e_lr,
                        'e_hash': e_hash,
                        'sup_sur_dir': sup_sur_dir,
                        'suppressive': suppressive,
                        'retina_index': retina_index if retina_index != 'all' else key,
                        'precondition': 'gaussian blur' if (len(preconditions) != 0) else None,
                        'flipped': args.flip_mei,
                        'dir_prefix': dir_prefix,
                        'models_config_name': models_config_name
                    },
                    project=f"v3-{s_str}-MEI-{data_type}-{mei_dir_str}",
                    entity="retinal-circuit-modeling",
                    dir=log_dir
                )
                suppressive_mei = SuppressiveSurroundEnsembleMEI(
                    models=model,
                    cell_index=cell_index,
                    exciting_mei=mei,
                    input_shape=(
                        1,
                        1,
                        get_model_temp_reach(model[0].config_dict),
                        80, 90,
                    ),
                    preconditions=preconditions,
                    postprocessing=pps,
                    learning_rate=lr,
                    device="cuda",
                    optimizer=optimizer,
                    suppressive=suppressive,
                    data_key=key,
                    mei_area_estimation=mei_size_estimation,
                    mei_estimation_config=estimation_config

                )
                if suppressive_mei.cell_type is None:
                    print('cell type estimated RFs are only for classified cells')
                    continue
                # compares the activation of the MEI and the activation of the MEI when setting
                # the area of surround optimization to 0

                mei_act, masked_mei_act = suppressive_mei.check_mask_influcence_on_mei()

                wandb.log({'mei_activation': mei_act, 'masked_mei_activation': masked_mei_act,
                           'activation': -1*masked_mei_act, 'suppression ratio': 1})
                wandb.config.update({'cell_type': suppressive_mei.cell_type})
                stopper = ActivationIncrease(initial_activation=-1, patience=500, minimal_change=0.00001, max_steps=10000)
                tracker = SuppressiveLoggingTracker(
                    log_dir=os.path.join(
                        log_dir,
                        "meis",
                        "data",
                        data_type,
                        f"retina{model[0].config_dict['retina_index']}",
                        f'{mei_dir_name}_{data_key}',
                        f"cell_{cell_name}", mei_settings,
                        f"{suppressive_str}_surround", sup_sur_dir
                    ),
                    seed=seed,
                    log_frequency=1,
                    wandb_log=True,
                    mei=suppressive_mei,
                    masked_mei_activation=masked_mei_act,
                    activation=EvaluationObjective(1),
                    state=PostProcessedInputObjective(200),
                    p_grad=GradientObjective(200),
                    whole_mei=WholeMeiObjective(200, mei=suppressive_mei),
                    masked_surround=MaskedSurroundObjective(200, mei=suppressive_mei),
                    video_log_frequency=200
                )
                optimize(suppressive_mei, stopper=stopper, tracker=tracker, save_tracks_interval=200)
                wandb.finish()

