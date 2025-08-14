import torch
import numpy as np
from neuralpredictors.training import LongCycler
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, ReduceLROnPlateau
from tqdm import tqdm
import wandb
from training.measures import variance_of_predictions, correlation
from training.metrics import SingleRetinaMetric, MultiRetinaMetric
from training.train_steps import train_log_epoch, model_step, valid_log_step, \
    valid_log_epoch, init_epoch_metrics, train_step, log_model, handle_split_feature_training, \
    train_log_step


class BaseTrainer:
    def __init__(self, epochs,
                 dataloaders,
                 dataset_config,
                 model,
                 optimizer,
                 loss_function,
                 scheduler,
                 device,
                 model_dir,
                 weight_dir,
                 stats_dir,
                 stopper_patience,
                 regularizer_start,
                 size,
                 max_coordinate,
                 img_h,
                 img_w,
                 config_dict,
                 wandb_log,
                 n_iterations,
                 fancy_nonlin,
                 multi_nonlin,
                 save_every_epoch,
                 metrics = None,
                 learn_filter=True,
                 split_feature_training=False,
                 split_feature_start=0,
                 model_name='best_model.m',
                 starting_epoch=0,
                 ):
        self.save_every_epoch = save_every_epoch
        self.epochs = epochs
        self.dataloaders = dataloaders
        self.data_keys = dataloaders["train"].keys()
        self.model = model
        self.dataset_config = dataset_config
        self.optimizer = optimizer
        self.loss_function = loss_function
        self.scheduler = scheduler
        self.device = device
        self.model_dir = model_dir
        self.weight_dir = weight_dir
        self.stats_dir = stats_dir
        self.stopper_patience = stopper_patience
        self.regularizer_start = regularizer_start
        self.patience = stopper_patience
        self.size = size
        self.max_coordinate = max_coordinate
        self.img_h = img_h
        self.img_w = img_w
        self.config_dict = config_dict
        self.wandb_log = wandb_log
        self.n_iterations = n_iterations
        self.fancy_nonlin = fancy_nonlin
        self.multi_nonlin = multi_nonlin
        self.learn_filter = learn_filter
        self.split_feature_training = split_feature_training
        self.split_feature_start = split_feature_start
        self.grad_step = 0
        self.model_name = model_name
        self.starting_epoch = starting_epoch

        if not self.learn_filter and not self.fancy_nonlin:
            self.epochs = 1

        self.metrics = {}
        if metrics is None:
            metrics = ['loss/train', 'loss/poisson_loss','loss/valid',
                    'correlation/train', 'correlation/valid',
                   'l1_penalty/train', 'spatial_penalty/train',
                   'variance/train', 'variance/valid', 'sc_correlation/train',
                   'sc_correlation/valid', 'variance/train/true', 'variance/valid/true']
        if wandb_log:
            wandb.define_metric('epoch')
            wandb.define_metric('batch')

        for name, param in model.named_parameters():
            wandb.define_metric(f'grad/{name}', step_metric='batch')
            wandb.define_metric(f'weight/{name}', step_metric='batch')

        for metric in metrics:
            if self.data_keys is None:
                m = SingleRetinaMetric(metric)
            else:
                m = MultiRetinaMetric(metric, data_keys=self.data_keys)
            self.metrics[metric] = m
            if wandb_log:
                wandb.define_metric(metric, step_metric='epoch')
            wandb.define_metric('lr', step_metric='epoch')


    def init_epoch_metrics(self, metrics):
        return [{x: [] for x in self.data_keys} for _ in metrics]


    def valid_loop(self, epoch):
        self.model.eval()
        epoch_metrics = init_epoch_metrics(self.metrics, self.data_keys)

        with torch.no_grad():
            for batch_no, (data_key, data) in tqdm(
                    enumerate(LongCycler(self.dataloaders["validation"])),
                    total=len(LongCycler(self.dataloaders["validation"]))):

                images, responses = data[0], data[1]
                if (len(images.shape) == 6) and (images.shape[0] == 1):
                    images = images.squeeze(0)
                    responses = responses.squeeze(0)
                images = images.double().to(self.device)
                responses = responses.transpose(1, 2)
                responses = (
                    torch.flatten(responses, start_dim=0, end_dim=1)
                    .to(self.device)
                    .contiguous()
                )
                responses = torch.squeeze(responses, -1)
                if len(responses.shape) == 1:
                    responses = responses.unsqueeze(1)
                output = model_step(
                    images=images,
                    model=self.model,
                    max_coordinate=self.max_coordinate,
                    rf_size=self.size,
                    h=self.img_h,
                    w=self.img_w,
                    data_key=data_key,
                )
                valid_prediction_variance = variance_of_predictions(output)
                corr = correlation(output, responses, 1e-12)

                valid_loss = self.loss_function(output, responses)

                valid_log_step(corr, valid_loss=valid_loss,
                               variance=valid_prediction_variance,
                               data_key=data_key,
                               epoch_metrics=epoch_metrics)
            if epoch == self.starting_epoch:
                self.metrics['variance/valid/true'].add(
                    variance_of_predictions(responses), data_key=data_key)

            print(self.model_dir)
            valid_log_epoch(
                epoch,
                self.stats_dir,
                self.data_keys,
                self.wandb_log,
                self.metrics,
                epoch_metrics,
            starting_epoch=self.starting_epoch)

            list_corrs = []
            list_losses = []
            for data_key in self.data_keys:
                list_corrs.append(self.metrics['correlation/valid'].values[data_key])
                list_losses.append(self.metrics['loss/valid'].values[data_key])
            list_corrs = np.stack(list_corrs)
            list_losses = np.stack(list_losses)
            print('list corrs', list_corrs.shape)
            stop, patience = log_model(model=self.model,
                                       epoch=epoch,
                                       save_every_epoch=self.save_every_epoch,
                                       avg_valid_corr=np.mean(
                                           [x[-1] for x in self.metrics['correlation/valid'].values.values()]),
                                       max_avg_valid_corr=np.max(np.mean(list_corrs, axis=0)[:-1], axis=0) if len(
                                           np.mean(list_corrs, axis=0)[:-1]) > 0 else -1,
                                       weight_dir=self.weight_dir,
                                       optimizer=self.optimizer,
                                       scheduler=self.scheduler,
                                       stopper_patience=self.stopper_patience,
                                       patience=self.patience,
                                       avg_valid_loss=np.mean(list_losses[:, -1]),
                                       min_avg_valid_loss=np.min(np.mean(list_losses, axis=0)[:-1]) if (list_losses.shape[1] > 1) else 10000,
                                       model_name=self.model_name, starting_epoch=self.starting_epoch)
            self.patience = patience
            print(f'patience: {self.patience}, stopper_patience: {self.stopper_patience}')
        return stop

    def train_loop(self, epoch):
        handle_split_feature_training(
            epoch=epoch,
            patience=self.patience,
            model=self.model,
            data_keys=self.data_keys,
            device=self.device,
            weight_dir=self.weight_dir,
            stopper_patience=self.stopper_patience,
            split_feature_training=self.split_feature_training,
            split_feature_start=self.split_feature_start,
            optimizer=self.optimizer,
        )
        self.model.train()

        epoch_metrics = init_epoch_metrics(self.metrics, self.data_keys)

        for batch_no, (data_key, data) in tqdm(
                enumerate(LongCycler(self.dataloaders["train"])),
                total=self.n_iterations,
                desc="Epoch {}".format(epoch),
        ):

            images, responses = data[0], data[1]
            if (len(images.shape) == 6) and (images.shape[0] == 1):
                images = images.squeeze(0)
                responses = responses.squeeze(0)

            responses = responses.transpose(1, 2).to(self.device).contiguous()
            responses = torch.flatten(responses, start_dim=0, end_dim=1)
            images = images.to(self.device)
            loss, penalty, prediction_variance, corr = train_step(
                images=images.to(self.device),
                responses=responses.to(self.device),
                model=self.model,
                loss_function=self.loss_function,
                optimizer=self.optimizer,
                rf_size=self.size,
                max_coordinate=self.max_coordinate,
                h=self.img_h,
                w=self.img_w,
                penalty_coef=1,
                data_key=data_key,
                epoch=epoch,
                regularizer_start=self.regularizer_start,
                track_gradients=True,
                grad_step=self.grad_step,
            )
            # print('loss: ', loss)
            self.grad_step += 1
            if isinstance(self.scheduler, CosineAnnealingWarmRestarts):
                self.scheduler.step(self.grad_step)
                wandb.log({'lr': self.optimizer.param_groups[0]['lr'],
                           'batch': self.grad_step})
                print('lr: ', self.optimizer.param_groups[0]['lr'])

            train_log_step(corr,
                           loss=loss,
                           penalty=penalty,
                           prediction_variance=prediction_variance,
                           data_key=data_key,
                           epoch_metrics=epoch_metrics)
            if epoch <= self.starting_epoch+1:
                self.metrics['variance/train/true'].add(variance_of_predictions(responses),
                                                   data_key=data_key)
        if isinstance(self.scheduler, ReduceLROnPlateau):
            wandb.log({'lr': self.optimizer.param_groups[0]['lr'],
                       'epoch': epoch})
            print('lr: ', self.optimizer.param_groups[0]['lr'])

        train_log_epoch(epoch=epoch,
                        stats_dir=self.stats_dir,
                        data_keys=self.data_keys,
                        wandb_log=self.wandb_log,
                        model=self.model,
                        multi_nonlin=self.multi_nonlin,
                        fancy_nonlin=self.fancy_nonlin,
                        metrics=self.metrics,
                        epoch_metrics=epoch_metrics
                        )

    def train(self):
        if self.epochs == 1:
            wandb.finish()
            return self.metrics
        for epoch in range(1 + self.starting_epoch, self.epochs + self.starting_epoch):
            self.train_loop(epoch)

            stop = self.valid_loop(epoch)
            if stop:
                print('stopping criteria met')
                return self.metrics

        return self.metrics