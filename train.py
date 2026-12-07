""" Trains a DeepLabv3 model from a configuration file

Usage:
    python train.py --config config/config.yaml
"""

import argparse
import os

import torch
import yaml

from models import DeepLabWrapper
from utils import get_dataloader, Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train a DeepLabv3 off-road segmentation model')
    parser.add_argument('--config', default='config/config.yaml', help='path to the YAML config file')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # create an output directory for the model if one doesn't exist
    os.makedirs('runs', exist_ok=True)

    # create dataloaders
    dataloaders = get_dataloader(config['DATA_PATH'],
                                 batch_size=config['BATCH_SIZE'],
                                 resize_shape=(config['IMG_HEIGHT'], config['IMG_WIDTH']))
    print(f"Number of training samples: {len(dataloaders['train'].dataset)}")
    print(f"Number of validation samples: {len(dataloaders['valid'].dataset)}")

    # create the model
    model = DeepLabWrapper(backbone=config['BACKBONE'],
                           num_mask_channels=config['NUM_MASK_CHANNELS'],
                           aux_loss=config['IS_INCEPTION'])

    # train the model
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters, lr=float(config['LEARNING_RATE']))
    trainer = Trainer(model, dataloaders, criterion, optimizer,
                      num_epochs=config['NUM_EPOCHS'],
                      is_inception=config['IS_INCEPTION'])
    trainer.train()

    # save the model
    model_path = config.get('SAVE_MODEL_PATH') or f'runs/{config["BACKBONE"]}_v1.{config["NUM_EPOCHS"]}.pt'
    model.save_model(model_path)
    print(f'Model saved to {model_path}')


if __name__ == '__main__':
    main()
