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
from meis.MEI import ExcitingEnsembleMEI, optimize, get_cell_type_size
from meis.postprocessing import PNormConstraintAndClip

from meis.stoppers import ActivationIncrease
from meis.tracking import GradientObjective, LoggingTracker

from utils.global_functions import get_cell_names, PROJECT_DIR, DATA_DIR

parser = argparse.ArgumentParser()
parser.add_argument("--cell_index", default='None', type=str,
                    help="Index of cell to optimize. Use 'None' to run all.")
parser.add_argument("--optimizer", default="SGD", type=str,
                    help="Optimizer to use: 'SGD' or 'Adam'.")
parser.add_argument("--norm_value", default=2, type=float,
                    help="PNorm constraint value used for contrast clipping.")
parser.add_argument("--init_variance", default=0.25, type=float,
                    help="Variance of the initial MEI input tensor.")
parser.add_argument("--lr", default=5.0, type=float,
                    help="Learning rate for optimizer.")
parser.add_argument("--hash", default="wac", type=str,
                    help="Experiment identifier string for logging and outputs.")
parser.add_argument('--postprocessing', default='pnorm', type=str,
                    help="Postprocessing method to use (e.g., 'pnorm').")
parser.add_argument('--log_dir', default=DATA_DIR, type=str,
                    help="Directory for storing logs and results.")
parser.add_argument('--data_type', default='marmoset', type=str,
                    help="Dataset type (e.g., 'marmoset').")
parser.add_argument('--data_dir', default=DATA_DIR,
                    help="Directory containing dataset files.")
parser.add_argument('--data_key', default='04', type=str,
                    help="Dataset key corresponding to specific retina session.")
parser.add_argument('--redo', default=0, type=int,
                    help="Redo optimization even if output already exists (1 = yes, 0 = no).")
parser.add_argument('--config_dict', default='config_s4_fixed_r14',
                    help="Name of the config dictionary file that was used to train the model")
parser.add_argument('--model_config_file', default='test_cnn', type=str,
                    help="Filename of model config (JSON, no extension).")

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
        if data_key == '01':
            cells = list(range(235))
        else:
            cells = list(range(92))
    else:
        cells = [int(cell_index)]
    print('cells:', cells)
    if args.log_dir == 'None':
        log_dir = PROJECT_DIR
    else:
        log_dir = args.log_dir
    redo = args.redo == 1
    mei_seed = 18
    random.seed(mei_seed)

    init_variance = args.init_variance
    lr = args.lr

    print('norm:', args.norm_value)
    data_type = args.data_type
    hash = args.hash
    data_dir = args.data_dir
    if data_dir == 'None':
        data_dir = None
    nums_of_predictions = [1]

    models_config_name = args.model_config_file
    with open(f'{PROJECT_DIR}/configs/{models_config_name}.json', 'rb') as f:
        models_config = json.load(f)

    mei_dir_name = f"{models_config['mei_dir_prefix']}_{data_key}"
    filenames = models_config['filenames']
    directory_prefix = models_config['directory_prefix']
    config_dict_file = models_config['config_dict_file']
    combined = False

    seed = models_config['seeds']
    retina_index = models_config['retina_index']
    mei_dir = f'{log_dir}/meis/data/marmoset/retina{"None" if retina_index == "all" else retina_index}/{mei_dir_name}/'
    fn = models_config['model_fn']

    fixation_file = f'{PROJECT_DIR}/configs/config_s4_fixed_r14.yaml'
    model_dir = f'{log_dir}/models/{directory_prefix}_ev_0.15_cnn/{data_type}/retina{retina_index}/cell_None/'
    directory = f"{log_dir}/models/{directory_prefix}_ev_0.15_cnn/{data_type}/retina{retina_index}/cell_None/"

    assert len(filenames) == len(seed)

    with open(f'{PROJECT_DIR}/configs/{config_dict_file}.yaml', 'rb') as config_file:
        config_dict = yaml.unsafe_load(config_file)
    print(config_dict)

    # === Load model(s) from disk ===
    model = []
    for i, (filename, s) in enumerate(zip(filenames, seed)):
        _, m, _ = get_model_and_dataloader_based_on_setting( directory=directory,
                                                                filename=filename,
                                                                model_fn=fn,
                                                                device=device,
                                                                data_dir=data_dir,
                                                                performance='validation',
                                                                seed=s,
                                                                data_type=data_type,
                                                                config_dict=config_dict,
                                                                fixation_file=fixation_file,
                                                                stimulus_seed=0,
                                                            model_filename='best_model.m',
                                                            get_dataloader=False,
                                                            combined=combined
                                                                )
        model.append(m)

    # === Set up MEI optimization for the contrast (norm) value ===
    norm_values = [args.norm_value]
    print('model temp reach:', get_model_temp_reach(model[0].config_dict))
    mei_dir = model[0].config_dict["model_name"] if mei_dir_name == 'None' else mei_dir_name

    for norm_value in norm_values:
        print('actual norm', norm_value)
        for key in [data_key]:

            # === Define postprocessing configuration ===
            post_processing_dict = {"p": 2, "norm_value": norm_value}
            pps = [(PNormConstraintAndClip, post_processing_dict)]
            for cell_index in cells:
                cell_index = int(cell_index)

                for pp in pps:
                    for num_of_predictions in nums_of_predictions:
                        cell = cell_index
                        if args.optimizer == "SGD":
                            optimizer = torch.optim.SGD
                        else:
                            optimizer = torch.optim.Adam
                        scheduler = optim.lr_scheduler.ReduceLROnPlateau

                        cell_name = get_cell_names(
                            retina_index=key,
                            correlation_threshold=0,
                            explained_variance_threshold=0.15, config=model[0].config_dict['config']
                        )[cell_index]
                        cell_type = get_cell_type_size(cell_name, key)[1]
                        if cell_type is None:
                            print('skipping cell', cell_name, 'cell type is None')
                            continue
                        else:
                            print('cell', cell_name, 'cell type is', cell_type)

                        # === Prepare logging directory and skip if already exists ===
                        print('log_dir:', os.path.join(
                            log_dir,
                            "meis",
                            "data",
                            data_type,
                            f"retina{model[0].config_dict['retina_index']}",
                            mei_dir,
                            f"cell_{cell_name}",
                            f"{hash}_lr_{lr}_norm_{norm_value}_np_{num_of_predictions}_iv_{init_variance}_r{data_key}",
                            f"seed_{'_'.join([str(x) for x  in seed])}"))
                        if os.path.isdir(os.path.join(
                                log_dir,
                                "meis",
                                "data",
                                data_type,
                                f"retina{model[0].config_dict['retina_index']}",
                                mei_dir,
                                f"cell_{cell_name}",
                                f"{hash}_lr_{lr}_norm_{norm_value}_np_{num_of_predictions}_iv_{init_variance}_r{data_key}",
                                f"seed_{'_'.join([str(x) for x in seed])}")) and not redo:
                            print(f'cell {cell_index} already done, continuing')
                            continue
                        print('cell index', cell_index)

                        initial_state = None

                        preconditions = []
                        postprocessings = [pp]
                        # === Set up W&B logging ===
                        wandb.init(
                            config={
                                "model_name": mei_dir,
                                "filenames": filenames,
                                "cell": cell,
                                'cell_name': cell_name,
                                "lr": lr,
                                "seed": seed,
                                "optimizer": optimizer,
                                "mei_seed": mei_seed,
                                "random_initial": True,
                                "hash": hash,
                                "num_of_predictions": num_of_predictions,
                                "data_type": data_type,
                                "init_variance": init_variance,
                                'retina_index': retina_index if retina_index != 'all' else key,
                                **post_processing_dict
                            },
                            project=f"",
                            entity="", dir=log_dir
                        )
                        preconditions_names = [x[0] for x in preconditions]
                        postprocessings_names = [str(p[0]) for p in postprocessings]
                        wandb.config.update({"postprocessing": postprocessings_names})
                        wandb.config.update({"preconditions": preconditions_names})

                        for precondition in preconditions:
                            wandb.config.update(precondition[1])
                        for postprocessing in postprocessings:
                            wandb.config.update(postprocessing[1])

                        print(f"lr: {lr}", f"optimizer: {optimizer}")

                        # === Instantiate MEI optimizer ===
                        mei = ExcitingEnsembleMEI(
                            models=model,
                            cell_index=cell_index,
                            input_shape=(
                                1,
                                1,
                                get_model_temp_reach(model[0].config_dict),
                                80, 90,
                            ),
                            learning_rate=lr,
                            device=device,
                            preconditions=preconditions,
                            postprocessing=[pp],
                            seed=mei_seed,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            initial_input=initial_state,
                            num_of_predictions=num_of_predictions,
                            init_variance=init_variance,
                            contrast=norm_value,
                            data_key=key
                        )
                        stopper = ActivationIncrease(
                            initial_activation=-1, minimal_change=0.00001,
                            max_steps=40000, patience=500
                        )
                        tracker = LoggingTracker(
                            log_dir=os.path.join(
                                log_dir,
                                "meis",
                                "data",
                                data_type,
                                f"retina{model[0].config_dict['retina_index']}",
                                mei_dir,
                                f"cell_{cell_name}",
                                f"{hash}_lr_{lr}_norm_{norm_value}_np_{num_of_predictions}_iv_{init_variance}_r{data_key}",
                                f"seed_{'_'.join([str(x) for x in seed])}",
                            ),
                            seed=seed,
                            wandb_log=True,
                            log_frequency=2,
                            activation=EvaluationObjective(2),
                            state=PostProcessedInputObjective(500),
                            p_grad=GradientObjective(500),
                            video_log_frequency=500
                        )
                        print('starting to optimize')
                        optimize(
                            mei, stopper=stopper, tracker=tracker, save_tracks_interval=100
                        )
                        wandb.finish()
