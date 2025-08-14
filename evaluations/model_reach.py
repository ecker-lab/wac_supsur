def get_model_1st_layer_spatial_reach(model_config):
    if "spatial_dilation" in model_config.keys():
        dilation = model_config["spatial_dilation"]
    else:
        dilation = 1
    if model_config["spatial_input_kern"] is None:
        return 0
    print(model_config["spatial_input_kern"][0], dilation)
    return model_config["spatial_input_kern"][0] * dilation


def get_model_1st_layer_temp_reach(model_config):
    if "temporal_dilation" in model_config.keys():
        dilation = model_config["temporal_dilation"]
    else:
        dilation = 1
    return model_config["temporal_input_kern"] * dilation


def get_model_hidden_spat_reach(model_config):
    if "hidden_spatial_dilation" in model_config.keys():
        dilation = model_config["hidden_spatial_dilation"]
        if isinstance(dilation, (list, tuple)) and (len(dilation) != 0):
            dilation = dilation
    else:
        dilation = [1]*(model_config["layers"]-1)
        print(dilation, model_config[''])
    if model_config["spatial_hidden_kern"] is not None:
        reach = 0
        for i in range(model_config["layers"]-1):
            reach += (model_config["spatial_hidden_kern"][0]-1) * dilation[i]
        return reach
    else:
        return 0


def get_model_overall_spatial_reach(model_config):
    if "spatial_dilation" in model_config.keys():
        dilation = model_config["spatial_dilation"]
        if isinstance(dilation, (list, tuple)):
            dilation = dilation[0]
    else:
        dilation = 1
    if model_config["spatial_input_kern"] is None:
        reach = model_config["input_kern"][1]
    else:
        reach = (model_config["spatial_input_kern"][0]-1) * dilation + 1
    reach += get_model_hidden_spat_reach(model_config)
    return reach


def get_model_temp_reach(model_config):
    if "temporal_dilation" in model_config.keys():
        dilation = model_config["temporal_dilation"]
    else:
        dilation = 1
    reach = (model_config["temporal_input_kern"]-1) * dilation + 1
    layers = model_config["layers"]
    for _ in range(1, layers):
        reach += get_model_hidden_temp_reach(model_config)
    return reach


def get_model_hidden_temp_reach(model_config):
    if "hidden_temporal_dilation" in model_config.keys():
        dilation = model_config["hidden_temporal_dilation"]
        if isinstance(dilation, (list, tuple)):
            dilation = dilation[0]
    else:
        dilation = 1
    return (
        (model_config["temporal_hidden_kern"]-1) * dilation
        if model_config["temporal_hidden_kern"] is not None
        else 0
    )
