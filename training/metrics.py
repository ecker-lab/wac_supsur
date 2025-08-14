import numpy as np
import torch


def tensor_to_np(t: torch.Tensor):
    if isinstance(t, torch.Tensor):
        if t.requires_grad:
            t = t.detach()
        if t.device.type == 'cuda':
            t = t.cpu()
        t = t.numpy()
    return t

class BaseMetric:
    def __init__(self, name, values=None):
        self.name = name
        self.values = values

    def add(self, value, data_key=None):
        pass

    def add_mean(self, value_list, data_key=None):
        pass


class SingleRetinaMetric(BaseMetric):
    def __init__(self, name, values=None):
        if values is None:
            values = []
        super().__init__(name, values)

    def add(self, value, data_key=None):
        value = tensor_to_np(value)
        self.values.append(float(value))

    def add_mean(self, value_list, axis=None, data_key=None):
        if isinstance(value_list, torch.Tensor):
            if value_list.requires_grad:
                value_list = value_list.detach()
            if value_list.device.type == 'cuda':
                value_list = value_list.cpu()
            value_list = value_list.numpy()

        self.values.append(np.mean(value_list, axis=axis))


class MultiRetinaMetric(BaseMetric):
    def __init__(self, name, data_keys, values=None):
        if values is None:
            values = {x: [] for x in data_keys}
        super().__init__(name, values)

    def add(self, value, data_key=None):
        if not np.isscalar(value):
            value = tensor_to_np(value)
        self.values[data_key].append(value)

    def add_mean(self, value_list, axis=None, data_key=None):
        #print('value_list device type:', value_list.device.type)
        '''
        if isinstance(value_list, torch.Tensor):
            if value_list.requires_grad:
                value_list = value_list.detach()
            if value_list.device.type == 'cuda':
                value_list = value_list.cpu()
            value_list = value_list.numpy()
        '''
        if len(value_list) == 0:
            self.values[data_key].append(np.nan)
        else:
            if isinstance(value_list, torch.Tensor):
                if value_list.numel() == 0:
                    print(f"[Warning] value_list tensor for '{data_key}' is empty. Skipping.")
                    return
                value_list = value_list.detach().cpu().numpy()

            elif isinstance(value_list, list):
                if len(value_list) == 0:
                    print(f"[Warning] value_list list for '{data_key}' is empty. Skipping.")
                    return
                if isinstance(value_list[0], torch.Tensor):
                    value_list = [v.detach().cpu().numpy() for v in value_list]
                    value_list = np.array(value_list)

            # TODO: check why this is value_list[0] and not value_list
            self.values[data_key].append(np.mean(value_list, axis=axis))




