import os
import yaml
import torch

def load_config(config_path='config.yaml'):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def configure_device(use_gpu=True):
    if use_gpu and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'Using GPU: {torch.cuda.get_device_name(0)}')
    else:
        device = torch.device('cpu')
        print('Using CPU')
    return device

config = load_config()
device = configure_device(config['gpu']['use_gpu'])
