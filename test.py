""" Runs the trained model on a single image and shows / saves the segmentation

Usage:
    # any image of your own
    python test.py --image path/to/photo.jpg --save media/my_result.png

    # a sample from the Yamaha-CMU dataset (needs the dataset in data/, see README)
    python test.py
"""

import argparse
import os
import os.path as op

import matplotlib
import numpy as np
from PIL import Image
import yaml

from models import DeepLabWrapper
from utils import display_example_pair, vis_segmentation, vis_grid_4x3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Segment an image with the trained model')
    parser.add_argument('--config', default='config/config.yaml', help='path to the YAML config file')
    parser.add_argument('--model', default=None, help='model file (default: LOAD_MODEL_PATH from config)')
    parser.add_argument('--image', default=None,
                        help='image to segment (default: a sample from the dataset in DATA_PATH)')
    parser.add_argument('--save', default=None, help='save the result figure to this file instead of showing it')
    parser.add_argument('--grid', action='store_true',
                        help='also show the 4x3 comparison grid (needs the dataset)')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.save:
        matplotlib.use('Agg')  # no window needed when saving to a file
    import matplotlib.pyplot as plt

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    model_path = args.model or config['LOAD_MODEL_PATH']

    if args.image:
        example_image = Image.open(args.image).convert('RGB')
    else:
        sample_dir = op.join(config['DATA_PATH'], 'train', 'iid000008')
        if not op.isdir(sample_dir):
            raise SystemExit(f"Dataset sample '{sample_dir}' not found. Pass --image <file> "
                             f"or download the dataset (see README).")
        example_image = Image.open(op.join(sample_dir, 'rgb.jpg')).convert('RGB')
        example_mask = Image.open(op.join(sample_dir, 'labels.png'))
        display_example_pair(np.array(example_image), np.array(example_mask.convert('RGB')))

    w, h = example_image.size
    model = DeepLabWrapper(model_path=model_path, input_shape=(w, h))
    predicted_mask = model.process(example_image)

    vis_segmentation(np.array(example_image), np.array(predicted_mask), show=not args.save)
    if args.save:
        out_dir = op.dirname(args.save)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        plt.savefig(args.save, bbox_inches='tight')
        print(f'Result saved to {args.save}')

    if args.grid:
        vis_grid_4x3(model.model, config['DATA_PATH'])
        plt.show()


if __name__ == '__main__':
    main()
