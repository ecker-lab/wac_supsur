import torch
import numpy as np
import wandb
from torch.cuda.amp import GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau

from datasets.stas import (crop_around_receptive_field)
from training.measures import variance_of_predictions, correlation

from training.metrics import SingleRetinaMetric, MultiRetinaMetric

scaler = GradScaler()

def init_epoch_metrics(metrics, data_keys):
    epoch_metrics = {}
    for metric in metrics:
        if data_keys is None:
            m = SingleRetinaMetric(metric.name)
        else:
            m = MultiRetinaMetric(metric, data_keys=data_keys)
        epoch_metrics[metric] = m
    return epoch_metrics

def init_metrics_from_names(metric_names, data_keys):
    metrics = {}
    for metric in metric_names:
        if data_keys is None:
            m = SingleRetinaMetric(metric)
        else:
            m = MultiRetinaMetric(metric, data_keys=data_keys)
        metrics[metric] = m
    return metrics

def make_numpy(v):
    if isinstance(v, float) or isinstance(v, int):
        if np.isfinite(v):
            return v
        else:
            return 0.0
    elif isinstance(v, torch.Tensor):
        v = torch.nan_to_num(v, nan=0.0, posinf=1e5, neginf=-1e5)
        return v.detach().cpu().numpy()

def safe_log_dict(metrics):
    clean_metrics = {k: make_numpy(v) for k, v in metrics.items()}
    wandb.log(clean_metrics)

def model_step(
        images, model, max_coordinate=None, rf_size=None, h=150, w=200, data_key=None
):
    if isinstance(rf_size, int):
        cur_rf_size = (rf_size, rf_size)
    elif len(rf_size) == 3:
        cur_rf_size = rf_size[1:]
    else:
        cur_rf_size = rf_size
    if cur_rf_size != (h, w):
        images = crop_around_receptive_field(
            max_coordinate=max_coordinate, images=images, rf_size=cur_rf_size, h=h, w=w
        )
    if images.shape != cur_rf_size:
        output = None
    output = model(images.double(), data_key=data_key)
    if len(output.shape) == 1:
        output = torch.unsqueeze(output, 1)
    elif (len(output.shape) >= 3) and (output.shape[2] == 1):
        output = torch.squeeze(output, 2)

    return output

def train_step(
        images,
        responses,
        optimizer,
        model,
        loss_function,
        rf_size=None,
        max_coordinate=None,
        h=150,
        w=200,
        regularization=True,
        penalty_coef=1,
        data_key=None,
        regularizer_start=0,
        epoch=None,
        track_gradients=True,
        grad_step=0,
        clip_gradients=False,
):
    if regularizer_start != 0:
        assert epoch is not None
    optimizer.zero_grad()
    output = model_step(
        images, model, max_coordinate, rf_size, h, w, data_key=data_key
    )

    if output is None:
        return None, None, None, None, None, None
    prediction_var = variance_of_predictions(output)
    if output.shape != responses.shape:
        responses = responses.squeeze(-1)
    assert output.shape == responses.shape

    corr = correlation(output, responses, 1e-12)

    if regularization and ((epoch is None) or (epoch >= regularizer_start)):
        core_spatial, core_temporal, l1 = model.regularizer(data_key=data_key)
        penalty = core_spatial + core_temporal + l1
    else:
        penalty = 0
        core_spatial, core_temporal, l1 = (
            torch.Tensor([0]),
            torch.Tensor([0]),
            torch.Tensor([0]),
        )
    output= output.view(images.shape[0], -1)
    responses = responses.view(images.shape[0], -1)
    loss = loss_function(output.double(), responses.double()) + penalty_coef * penalty

    loss.backward()

    if track_gradients:
        grad_dict = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.data.norm(2)
                weight_norm = param.data.norm(2)
                grad_dict[f'grad/{name}'] = grad_norm
                grad_dict[f'weight/{name}'] = weight_norm

        grad_dict['batch'] = grad_step
        grad_dict['loss/epoch/train'] = loss
        grad_dict['corr/epoch/train'] = corr
        wandb.log(grad_dict)
    if clip_gradients:
        print('clipping grads')
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e3)
    optimizer.step()
    return loss, [core_spatial, core_temporal, l1], prediction_var, corr


def save_checkpoint(epoch, model, path, optimizer, valid_corr):
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "valid_corr": valid_corr,
        },
        path,
    )


def train_log_step(corr,
                   loss,
                   penalty,
                   prediction_variance,
                   data_key,
                   epoch_metrics,
                   ):

    epoch_metrics['loss/train'].add(loss, data_key=data_key)
    epoch_metrics['variance/train'].add(prediction_variance, data_key=data_key)
    epoch_metrics['correlation/train'].add_mean(corr, data_key=data_key)
    epoch_metrics['sc_correlation/train'].add(corr[0], data_key=data_key)
    epoch_metrics['l1_penalty/train'].add(penalty[-1], data_key=data_key)
    epoch_metrics['spatial_penalty/train'].add(penalty[0], data_key=data_key)

    return epoch_metrics

def train_log_epoch(epoch,
                    stats_dir,
                    data_keys,
                    wandb_log,
                    model,
                    multi_nonlin,
                    fancy_nonlin,
                    metrics,
                    epoch_metrics,
                    ):
    avg_train_corr = []
    avg_train_loss = []
    avg_ema_train_loss = []
    # print('epoch locations:', model.readout._modules[list(data_keys)[0]]._mu[0, :, 0])

    for key in data_keys:
        metrics['correlation/train'].add_mean(epoch_metrics['correlation/train'].values[key],
                                              data_key=key)
        metrics['sc_correlation/train'].add_mean(np.stack(epoch_metrics['sc_correlation/train'].values[key]),
                                                 data_key=key, axis=0)
        metrics['loss/train'].add_mean(epoch_metrics['loss/train'].values[key], data_key=key)
        metrics['loss/poisson_loss'].add(epoch_metrics['loss/poisson_loss'], data_key=key)
        metrics['l1_penalty/train'].add_mean(epoch_metrics['l1_penalty/train'].values[key], data_key=key)
        metrics['spatial_penalty/train'].add_mean(epoch_metrics['spatial_penalty/train'].values[key], data_key=key)
        metrics['variance/train'].add_mean(epoch_metrics['variance/train'].values[key], data_key=key)

        if 'ema_loss/train' in metrics.keys():
            metrics['ema_loss/train'].add_mean(epoch_metrics['ema_loss/train'].values[key], data_key=key)
            avg_ema_train_loss.append(metrics['ema_loss/train'].values[key][-1])

        print("")
        avg_train_loss.append(metrics['loss/train'].values[key][-1])
        avg_train_corr.append(metrics['correlation/train'].values[key][-1])
        print(
            f"avg train correlation {key}:", metrics['correlation/train'].values[key][-1]
        )
        print(
            f"avg train loss {key}: ",
            metrics['loss/train'].values[key][-1],
            f"spatial penalty {key}:",
            metrics['spatial_penalty/train'].values[key][-1],
            f"l1 penalty {key}:",
            metrics['l1_penalty/train'].values[key][-1],
        )
        print(
            f"variances {key}:",
            metrics['variance/train'].values[key][-1],
            f"actual variance {key}:",
            metrics['spatial_penalty/train'].values[key][-1],
        )
        print(f'SC train correlations {key}:',
              metrics['sc_correlation/train'].values[key][-1],
              )
        if wandb_log:
            log_dict = {}
            for metric_name, metric in metrics.items():
                if (metric_name != 'sc_correlation/train') and ('train' in metric_name):
                    print(metric_name)
                    log_dict[f'{metric.name}/{key}'] = metric.values[key][-1]
            log_dict['epoch'] = epoch
            wandb.log(
                log_dict,
            )
            train_sc_corr_dict = {
                f'sc_correlation/train/{key}/cell_{x}': metrics['sc_correlation/train'].values[key][-1][x] for x in
                range(len(metrics['sc_correlation/train'].values[key][-1]))}
            train_sc_corr_dict['epoch']: epoch
            wandb.log(train_sc_corr_dict)
    print("")
    print("total avg train correlation:", np.mean(avg_train_corr))
    print("total avg train loss:", np.mean(avg_train_loss))
    if 'ema_loss/train' in metrics.keys():
        print("total avg all frequency loss:", np.mean(avg_ema_train_loss)
              )
        print("total avg normal loss", np.mean(avg_train_loss) - np.mean(avg_ema_train_loss))
    if (not multi_nonlin) and fancy_nonlin:
        if not isinstance(model.nonlinearity.b, torch.nn.modules.ParameterDict):
            print('b:', model.nonlinearity.b.detach().cpu().item())
            print('w:', model.nonlinearity.w.detach().cpu().item())
    elif multi_nonlin:
        for key in data_keys:
            print(f'b {key}:', model.nonlinearity.b[key].detach().cpu())
            print(f'w {key}:', model.nonlinearity.w[key].detach().cpu())
    if wandb_log:
        wandb.log(
            {
                "loss/train/avg": np.mean(avg_train_loss),
                "correlation/train/avg": np.mean(avg_train_corr),
                "epoch": epoch
            },
        )
        if multi_nonlin:
            for key in data_keys:
                wandb.log(
                    {
                        f"b/{key}": model.nonlinearity.b[key].detach().cpu(),
                        f"w/{key}": model.nonlinearity.w[key].detach().cpu(),
                        'epoch': epoch,
                    },
                )
        elif fancy_nonlin:
            if not isinstance(model.nonlinearity.b, torch.nn.modules.ParameterDict):
                wandb.log(
                    {
                        "b": model.nonlinearity.b.detach().cpu().item(),
                        "w": model.nonlinearity.w.detach().cpu().item(),
                        'epoch': epoch,
                    },

                )

def valid_log_step(corr, valid_loss, variance, data_key, epoch_metrics):

        if isinstance(valid_loss, tuple):
            valid_loss, ema_valid_loss = valid_loss
            corr, ema_valid_corr = corr
            epoch_metrics['ema_correlation/valid'].add(ema_valid_corr[0], data_key=data_key)
            epoch_metrics['ema_loss/valid'].add(ema_valid_loss, data_key=data_key)
        epoch_metrics['correlation/valid'].add_mean(corr[0], data_key=data_key)
        epoch_metrics['loss/valid'].add(valid_loss, data_key=data_key)
        epoch_metrics['sc_correlation/valid'].add(corr[0], data_key=data_key)
        epoch_metrics['variance/valid'].add(variance, data_key=data_key)


def valid_log_epoch(epoch,
                    stats_dir,
                    data_keys,
                    wandb_log,
                    metrics,
                    epoch_metrics,
                    starting_epoch=0
                    ):
    avg_valid_corr = []
    avg_valid_loss = []


    for key in data_keys:
        #if epoch == starting_epoch:
        metrics['variance/valid/true'].add_mean(epoch_metrics['variance/valid/true'].values[key],
                                                          data_key=key)
        metrics['variance/valid'].add_mean(epoch_metrics['variance/valid'].values[key], data_key=key)
        metrics['loss/valid'].add_mean(epoch_metrics['loss/valid'].values[key], data_key=key)
        metrics['correlation/valid'].add_mean(epoch_metrics['correlation/valid'].values[key], data_key=key)
        metrics['sc_correlation/valid'].add_mean(np.stack(epoch_metrics['sc_correlation/valid'].values[key]),
                                                 axis=0, data_key=key)

        # single_correlations[key] = np.mean(
        #     epoch_retina_valid_correlations[key], axis=0
        # )
        #
        # retina_valid_correlations[key].append(single_correlations[key])

        avg_valid_corr.append(metrics['correlation/valid'].values[key][-1])
        print(f"avg valid corr {key}:", avg_valid_corr[-1])
        avg_valid_loss.append(metrics['loss/valid'].values[key][-1])
        print(f"avg valid loss {key}:", avg_valid_loss[-1])


        print(
            f"avg valid variance {key}:",
            metrics['variance/valid'].values[key][-1],
        ),
        print(
            f"true prediction variance {key}:",
            metrics['variance/valid/true'].values[key][-1],
        )
        print(f'SC valid correlations {key}:',
              metrics['sc_correlation/valid'].values[key][-1]
              )
        print()
        if wandb_log:
            log_dict = {}
            for metric_name, metric in metrics.items():
                if (metric_name != 'sc_correlation/valid') and ('valid' in metric_name):
                    log_dict[f'{metric.name}/{key}'] = metric.values[key][-1]
            log_dict['epoch'] = epoch
            wandb.log(
                log_dict,
            )

            sc_log_dict = {
                f'sc_correlation/valid/{key}/cell_{x}': metrics['sc_correlation/valid'].values[key][-1][x] for x in
                range(len(metrics['sc_correlation/valid'].values[key][-1]))}
            sc_log_dict['epoch'] = epoch
            wandb.log(sc_log_dict)
    print(
        "total avg valid correlation:", np.mean(avg_valid_corr), avg_valid_corr
    )
    print("total avg valid loss:", np.mean(avg_valid_loss))
    avg_valid_corr = np.mean(avg_valid_corr)
    avg_valid_loss = np.mean(avg_valid_loss)

    print()
    if wandb_log:
        wandb.log(
            {
                "loss/valid/avg": avg_valid_loss,
                "correlation/valid/avg": avg_valid_corr,
                "epoch": epoch
            },
        )



def log_model(model, epoch, save_every_epoch, avg_valid_corr,
              max_avg_valid_corr,
              weight_dir, optimizer, scheduler, stopper_patience,
              patience, avg_valid_loss=None,
              min_avg_valid_loss=None,
              model_name='best_model.m',
              starting_epoch=0
              ):
    stop = False
    if isinstance(save_every_epoch, int):
        if save_every_epoch != 0:
            if epoch % save_every_epoch == 0:
                print(
                    f"Saving model epoch {epoch}:{avg_valid_corr}"
                )
                # max_avg_valid_corr = avg_valid_corr
                save_checkpoint(
                    epoch,
                    model=model,
                    path=f"{weight_dir}/model_e_{epoch}.m",
                    optimizer=optimizer,
                    valid_corr=avg_valid_corr,
                )
    elif save_every_epoch:
        print(
            f"Saving model epoch {epoch}:{avg_valid_corr}"
        )
        # max_avg_valid_corr = avg_valid_corr
        save_checkpoint(
            epoch,
            model=model,
            path=f"{weight_dir}/model_e_{epoch}.m",
            optimizer=optimizer,
            valid_corr=avg_valid_corr,
        )
    improved = (avg_valid_corr >= max_avg_valid_corr) if (scheduler.mode == 'max') else (avg_valid_loss <= min_avg_valid_loss)

    if (epoch == starting_epoch) or improved:
        patience = stopper_patience
        if scheduler.mode == 'max':
            print(
                f"Saving so far best model:{avg_valid_corr}, previous best:{max_avg_valid_corr} \n saving to {weight_dir}"
            )
        elif scheduler.mode == 'min':
            print(
                f"Saving so far best model:{avg_valid_loss}, previous best:{min_avg_valid_loss} \n saving to {weight_dir}"
            )
        save_checkpoint(
            epoch,
            model=model,
            path=f"{weight_dir}/{model_name}" if (epoch >= 0) or (epoch == starting_epoch) else f"{weight_dir}/initial_model.m",
            optimizer=optimizer,
            valid_corr=avg_valid_corr,
        )
    else:
        patience -= 1
        if patience == 0:
            stop = True
    if isinstance(scheduler, ReduceLROnPlateau):
        if scheduler.mode == 'max':
            scheduler.step(np.mean(avg_valid_corr))
        elif scheduler.mode == 'min':
            scheduler.step(np.mean(avg_valid_loss))

    return stop, patience

def log_ema_model(model, ema_model, epoch, save_every_epoch, avg_valid_corr,
              max_avg_valid_corr,
              weight_dir, optimizer, scheduler, stopper_patience,
              patience):
    log_model(model, epoch, save_every_epoch, avg_valid_corr,
              max_avg_valid_corr,
              weight_dir, optimizer, scheduler, stopper_patience,
              patience)
    if (epoch == 0) or (avg_valid_corr >= max_avg_valid_corr):
        save_checkpoint(epoch, ema_model,
                        path=f"{weight_dir}/best_ema_model.m" if epoch >= 0 else f"{weight_dir}/initial_ema_model.m",
                        optimizer=optimizer,
                        valid_corr=avg_valid_corr,
                        )



def handle_split_feature_training(epoch, patience, model, data_keys, device, weight_dir, stopper_patience,
                                  split_feature_training, split_feature_start, optimizer):
    """
    Handles the logic for starting the training of later features in the readout based on patience or predefined epoch.

    Args:
        epoch (int): Current epoch in training.
        patience (int): Current patience value.
        model (torch.nn.Module): The model being trained.
        data_keys (list): List of data keys used in training.
        device (torch.device): Device for training (e.g., 'cuda' or 'cpu').
        weight_dir (str): Directory to save weights.
        stopper_patience (int): Patience threshold for restarting feature training.
        split_feature_training (bool): Whether split feature training is enabled.
        split_feature_start (int): Epoch at which to start split feature training.
        optimizer (torch.optim.Optimizer): Optimizer used for training.

    Returns:
        int: Updated patience value.
    """

    if not split_feature_training:
        return patience

    # Check if we need to start training later features
    if split_feature_start <= 0:
        if (patience < 10) and not model.later_features[list(data_keys)[0]].requires_grad:
            # Save current model before starting training later features
            save_checkpoint(epoch, model, path=f"{weight_dir}/model_before_{epoch}.m",
                            optimizer=optimizer,
                            valid_corr=None)
            patience = stopper_patience
            print(f'Starting training later features because correlation not improving at epoch {epoch}')

            for key in data_keys:
                init_values = torch.randn(model.later_features[key].data.shape)
                init_values = (init_values / torch.max(torch.abs(init_values))) * \
                              torch.max(torch.abs(model.orig_features[key])).item() * 0.5
                model.later_features[key].data = init_values.to(device)
                model.later_features[key].requires_grad = True

    elif split_feature_start == epoch:
        # Start feature training at predefined epoch
        print(f'Starting training later features at predefined epoch {epoch}')
        save_checkpoint(epoch, model, path=f"{weight_dir}/model_before_{epoch}.m",
                        optimizer=optimizer,
                        valid_corr=None)
        for key in data_keys:
            init_values = torch.randn(model.later_features[key].data.shape)
            init_values = (init_values / torch.max(torch.abs(init_values))) * \
                          torch.max(torch.abs(model.orig_features[key])).item() * 0.5
            model.later_features[key].data = init_values.to(device)
            model.later_features[key].requires_grad = True

    return patience

