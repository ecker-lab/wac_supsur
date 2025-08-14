import argparse
import os
import yaml
import wandb
import torch
from training.trainers import train_cnn
from utils.global_functions import model_seed, DATA_DIR, PROJECT_DIR


parser = argparse.ArgumentParser()
parser.add_argument("--lr", default=8e-3, type=float, help="learning rate")
parser.add_argument(
    "--epochs", default=100, type=int, help="number of epochs to train for"
)
parser.add_argument("--num_of_frames", default=25, type=int)
parser.add_argument(
    "--data_path",
    default=DATA_DIR,
    type=str,
    help="path to the data, if None, the root of the project/data is considered",
)
parser.add_argument("--layers", default=3, type=int, help="")
parser.add_argument("--num_of_trials", default=25, type=int)
parser.add_argument("--batch_size", default=8, type=int)
parser.add_argument("--image_width", default=200, type=int)
parser.add_argument("--image_height", default=150, type=int)
parser.add_argument("--gamma", default=0.33, type=float)
parser.add_argument("--gamma_temp", default=0.33, type=float)
parser.add_argument("--l2", default=0.0, type=float)
parser.add_argument("--l1", default=0.1, type=float)
parser.add_argument("--scheduler_patience", default=10, type=int)
parser.add_argument("--subsample", default=1, type=int)
parser.add_argument("--cell_index", default="all", type=str)
parser.add_argument("--retina_index", default='04', type=str)
parser.add_argument("--log_dir", default=DATA_DIR, type=str)
parser.add_argument("--time_chunk", default=100, type=int)
parser.add_argument("--trial_portion", default=0.1, type=float)
parser.add_argument("--spatial_hidden_kernel_size", default=5, type=int)
parser.add_argument("--temporal_hidden_kernel_size", default=3, type=int)
parser.add_argument("--spatial_input_kernel_size", default=21, type=int)
parser.add_argument("--padding", default=0, type=int)
parser.add_argument("--core_nonlin", default="elu", type=str)
parser.add_argument("--x_shift", default=0.0, type=float)
parser.add_argument("--y_shift", default=0.0, type=float)
parser.add_argument("--hidden_channels", default='8 8 8', type=str)
parser.add_argument("--readout", default="isotropic", type=str)
parser.add_argument("--readout_nonlin", default="softplus", type=str)
parser.add_argument("--final_nonlinearity", default=0, type=int)
parser.add_argument("--stopper_patience", default=20, type=int)
parser.add_argument("--bias", default=1, type=int)
parser.add_argument("--readout_bias", default=0, type=int)
parser.add_argument("--init_mu_range", default=0.3, type=float)
parser.add_argument("--init_sigma", default=0.15, type=float)
parser.add_argument("--batch_norm", default='b', type=str)
parser.add_argument("--gmp", default=0, type=int)
parser.add_argument("--stride", default=1, type=int)
parser.add_argument("--spatial_dilation", default=1, type=int)
parser.add_argument("--temporal_dilation", default=1, type=int)
parser.add_argument("--hidden_spatial_dilation", default=1, type=int)
parser.add_argument("--hidden_temporal_dilation", default=1, type=int)
parser.add_argument("--init_source_grid", default=1, type=int)
parser.add_argument("--regularizer_start", default=0, type=int)
parser.add_argument("--directory_prefix", default="sup_sur_cnn")
parser.add_argument("--correlation_threshold", default=0.0, type=float)
parser.add_argument("--explainable_variance_threshold", default=0.15, type=float)
parser.add_argument("--normalize_responses", default=0, type=int)
parser.add_argument("--model_seed", default=-1, type=int)
parser.add_argument("--dataset", default="marmoset_data", type=str)
parser.add_argument("--wandb", default=1, type=int)
parser.add_argument("--config_file", default="config_s4_fixed_r14", type=str)
parser.add_argument("--stimulus_seed", default=0, type=str)
parser.add_argument('--hard_coded_trials', default='7 6 9 1 2 8 0 3;4 5')
parser.add_argument('--increasing_dilations', default=0, type=int)
parser.add_argument('--fancy_nonlin', default=1, type=int)
parser.add_argument('--multi_nonlin', default=1, type=int)
parser.add_argument('--loss', default='poisson', type=str)
parser.add_argument('--groups', default=1, type=int)
parser.add_argument('--freeze_first_layer', default=0, type=int)
parser.add_argument('--split_feature_training', default=0, type=int)
parser.add_argument('--start_feature_training', default=1, type=int)
parser.add_argument('--save_every_epoch', default=5, type=int)
parser.add_argument('--continue_training', default=0, type=int)

if __name__ == "__main__":
    cuda = torch.cuda.is_available()
    if cuda:
        device = "cuda"
    else:
        device = "cpu"

    print('cuda', cuda)

    args = parser.parse_args()

    with open(
        f"{PROJECT_DIR}/configs/{args.config_file}.yaml", "rb"
    ) as config_file:
        config_dict = yaml.unsafe_load(config_file)

    lr = args.lr
    start_trial = 0
    stimulus_seed = args.stimulus_seed
    epochs = args.epochs
    wandb_log = args.wandb == 1
    num_of_frames = args.num_of_frames
    num_of_trials = args.num_of_trials
    batch_size = args.batch_size
    groups = args.groups

    layers = args.layers
    if isinstance(groups, int):
        groups = [groups]*layers
    img_w = args.image_width
    img_h = args.image_height
    retina_index = args.retina_index
    correlation_threshold = args.correlation_threshold
    explainable_variance_threshold = args.explainable_variance_threshold
    x_shift = args.x_shift
    y_shift = args.y_shift
    crop = 0
    padding = args.padding
    bias = args.bias
    increasing_dilations = args.increasing_dilations == 1
    loss = args.loss

    readout_bias = args.readout_bias
    core_nonlin = args.core_nonlin
    readout_nonlin = args.readout_nonlin

    log_dir = args.log_dir
    final_nonlinearity = args.final_nonlinearity
    if args.fancy_nonlin==1:
        readout_nonlin = 'parametrized_softplus'
    if args.multi_nonlin==1:
        readout_nonlin = 'multi_softplus'

    if args.hard_coded_trials != 'No':
        train_trials = [int(x) for x in args.hard_coded_trials.split(';')[0].split(' ')]
        valid_trials = [int(x) for x in args.hard_coded_trials.split(';')[1].split(' ')]
        hard_coded_trials = train_trials, valid_trials
    else:
        hard_coded_trials = None

    batch_norm = [x for x in args.batch_norm.split(' ')]
    if len(batch_norm) == 1:
        batch_norm = batch_norm*layers

    if retina_index == '-1':
        retina_index = None
        print("loading data for all retinas")
    cell_index = args.cell_index
    subsample = args.subsample
    m_seed = args.model_seed
    if m_seed == -1:
        m_seed = model_seed

    initialize_source_grid = True
    if args.init_source_grid == 0:
        print(
            "Attention! Not initializing source grid, probably no STA data available. If you think STA data should "
            "be available, set to True"
        )
        initialize_source_grid = False

    sample_grid = None

    l1 = args.l1
    l2 = args.l2
    gamma = args.gamma
    gamma_temp = args.gamma_temp
    input_regularizer = "LaplaceL2norm"

    # full gaussian readout parameters
    readout = args.readout
    init_mu_range = args.init_mu_range
    init_sigma = args.init_sigma
    gmp = args.gmp
    start_feature_training = args.start_feature_training if args.start_feature_training >= 0 else None

    hidden_channels = args.hidden_channels
    print('hidden channels', hidden_channels)
    if isinstance(hidden_channels, str):
        hidden_channels = [int(x) for x in hidden_channels.split(' ')]
    if isinstance(hidden_channels, (list, tuple)):
        hidden_channels = [int(x) for x in hidden_channels]
        if len(hidden_channels) > layers:
            hidden_channels = hidden_channels[:layers]
        elif len(hidden_channels) < layers:
            hidden_channels = [x for x in hidden_channels] + [hidden_channels[-1]]
    spatial_input_kernel = (
        args.spatial_input_kernel_size,
        args.spatial_input_kernel_size,
    )
    temporal_input_kernel = num_of_frames
    spatial_hidden_kernel = (
        args.spatial_hidden_kernel_size,
        args.spatial_hidden_kernel_size,
    )
    temporal_hidden_kernel = args.temporal_hidden_kernel_size
    stride = args.stride
    spatial_dilation = args.spatial_dilation
    temporal_dilation = args.temporal_dilation
    hidden_spatial_dilation = int(args.hidden_spatial_dilation)
    hidden_temporal_dilation = int(args.hidden_temporal_dilation)
    if isinstance(hidden_spatial_dilation, int):
        hidden_spatial_dilation = (hidden_spatial_dilation,) * (layers - 1)
    if increasing_dilations:
        hidden_spatial_dilation = [x * (i + 1) for i, x in enumerate(hidden_spatial_dilation)]
        print(f'hidden spatial dilations are: {hidden_spatial_dilation}')

    if isinstance(hidden_temporal_dilation, int):
        hidden_temporal_dilation = (hidden_temporal_dilation,) * (layers - 1)
    time_chunk = args.time_chunk
    readout_bias = args.readout_bias
    core_nonlin = args.core_nonlin
    scheduler_patience = args.scheduler_patience
    flip_sta = True

    directory_prefix = args.directory_prefix
    normalize_responses = args.normalize_responses

    stopper_patience = args.stopper_patience
    regularizer_start = args.regularizer_start
    save_every_epoch = False if args.save_every_epoch == 0 else args.save_every_epoch

    if args.cell_index != "all":
        cell = int(args.cell_index)
    else:
        cell = None

    if args.data_path is None:
        basepath = os.path.dirname(os.path.abspath(__file__))
    else:
        basepath = args.data_path

    if args.log_dir == "None":
        log_dir = os.path.dirname(os.path.abspath(__file__))
    else:
        log_dir = args.log_dir

    data_type = config_dict["data_type"]

    os.listdir(f"{basepath}")
    neuronal_data_path = os.path.join(basepath, config_dict["response_path"])
    img_dir = os.path.join(basepath, config_dict["image_path"])

    dataloader_fn = "datasets.frame_movie_loader"
    dataloader_config = dict(
        config=config_dict,
        basepath=basepath,
        img_dir_name=img_dir,
        neuronal_data_dir=neuronal_data_path,
        all_image_path=img_dir,
        batch_size=batch_size,
        seed=None,
        train_frac=0.8,
        subsample=subsample,
        temporal_dilation=temporal_dilation,
        hidden_temporal_dilation=hidden_temporal_dilation,
        crop=0,
        num_of_trials_to_use=num_of_trials,
        start_using_trial=start_trial,
        num_of_frames=num_of_frames,
        num_of_hidden_frames=temporal_hidden_kernel,
        cell_index=None if cell_index == "all" else int(cell_index),
        retina_index=retina_index,
        device=device,
        time_chunk_size=time_chunk,
        num_of_layers=layers,
        cell_indices_out_of_range=True,
        explainable_variance_threshold=explainable_variance_threshold
        if explainable_variance_threshold > 0
        else None,
        oracle_correlation_threshold=None,
        normalize_responses=normalize_responses,
        full_img_h=300,
        full_img_w=350,
        padding=50,
        stimulus_seed=stimulus_seed,
        hard_coded=hard_coded_trials,
    )

    model_fn = "models.MultiRetinalFactorizedEncoder.build_initial"
    model_config = {
        "base_path": basepath,
        "hidden_channels": hidden_channels,
        "spatial_input_kern": spatial_input_kernel,
        "temporal_input_kern": temporal_input_kernel,
        "spatial_hidden_kern": spatial_hidden_kernel,
        "temporal_hidden_kern": temporal_hidden_kernel,
        "core_nonlinearity": core_nonlin,
        "stride": stride,
        "temporal_dilation": temporal_dilation,
        "spatial_dilation": spatial_dilation,
        "hidden_spatial_dilation": hidden_spatial_dilation,
        'hidden_temporal_dilation': hidden_temporal_dilation,
        "bias": bias == 1,
        "independent_bn_bias": True,
        "laplace_padding": None,
        "input_regularizer": input_regularizer,
        "layers": layers,
        "groups": groups,
        "gamma_input": gamma,
        "gamma_temporal": gamma_temp,
        "l1": l1,
        "l2": l2,
        "subsample": subsample,
        "elu_xshift": 0.0,
        "elu_yshift": 0.0,
        "padding": padding == 1,
        "batch_norm": batch_norm,
        "readout_type": readout,
        "final_nonlinearity": final_nonlinearity,
        "readout_nonlinearity": readout_nonlin,
        "init_mu_range": init_mu_range,
        "init_sigma": init_sigma,
        "readout_bias": readout_bias == 1,
        "retina_index": retina_index,
        "data_dir": basepath,
        "use_grid_mean_predictor": gmp,
        "initialize_source_grid": initialize_source_grid,
        "explainable_variance_threshold": explainable_variance_threshold
        if explainable_variance_threshold > 0
        else None,
        "oracle_correlation_threshold": correlation_threshold
        if correlation_threshold > 0
        else None,
        "config": config_dict,
        "img_h": img_h,
        "img_w": img_w,
        "cell_index": None if cell_index == "all" else cell_index,
        "flip_sta": flip_sta,
        "readout_init": False,
        "sample_grid": sample_grid
    }

    config = dict(
        dataloader_config=dataloader_config,
        dataloader_fn=dataloader_fn,
        model_config=model_config,
        directory_prefix=directory_prefix,
        lr=lr,
        epochs=epochs,
        model_fn=model_fn,
        gmp=gmp,
        readout=readout,
        regularizer_start=regularizer_start,
        stopper_patience=stopper_patience,
        basepath=basepath,
        log_dir=log_dir,
        device=device,
        seed=m_seed,
        wandb_log=wandb_log,
        config=config_dict,
        config_file=args.config_file,
        loss=loss,
        learn_filter=True,
        save_every_epoch=save_every_epoch

    )
    if wandb_log:
        run = wandb.init(
            config=config,
            project=f"sup-sur-multi-retinal-{data_type}-cnn-nm",
            entity="retinal-circuit-modeling",
            dir=log_dir
        )
        config['wandb_run'] = run

    print('Logging directory:', log_dir)
    print('Data directory:', basepath)
    print('Basepath:', basepath)
    train_cnn(**config)
