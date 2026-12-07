""" Runs the segmentation model on every frame of a video and saves the overlay video

Usage:
    python process_video.py --config config/video_config.yaml
    python process_video.py --input my_drive.mp4 --output media/my_drive_seg.mp4
"""

import argparse

import cv2
import numpy as np
import yaml

from models import DeepLabWrapper
from utils import draw_segmentation, open_video_writer


def process_video(model_path: str, data_path: str, output_path: str) -> None:
    """ Processes a video with a given model and writes the overlay video

    Args:
        model_path: path of the model to use
        data_path: path of the input video
        output_path: path of the output .mp4 video
    """
    video = cv2.VideoCapture(data_path)
    if not video.isOpened():
        raise SystemExit(f"Could not open video '{data_path}'")

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    model = DeepLabWrapper(model_path=model_path, input_shape=(width, height))
    writer = open_video_writer(output_path, width, height, fps)

    count = 0
    while True:
        ret, frame_bgr = video.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)  # model was trained on RGB images
        predicted_mask = np.array(model.process(frame_rgb))
        overlay_rgb = draw_segmentation(frame_rgb, predicted_mask)
        writer.write(cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
        count += 1
        print(f'\rProcessed {count}/{total} frames', end='', flush=True)

    print()
    video.release()
    writer.release()
    print(f'Saved segmented video to {output_path}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Segment every frame of a video')
    parser.add_argument('--config', default='config/video_config.yaml', help='path to the YAML config file')
    parser.add_argument('--input', default=None, help='input video (default: DATA_PATH from config)')
    parser.add_argument('--output', default=None, help='output video (default: SAVE_VIDEO from config)')
    parser.add_argument('--model', default=None, help='model file (default: LOAD_MODEL_PATH from config)')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    process_video(args.model or config['LOAD_MODEL_PATH'],
                  args.input or config['DATA_PATH'],
                  args.output or config['SAVE_VIDEO'])


if __name__ == '__main__':
    main()
