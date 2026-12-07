# Semantic Segmentation for Off-Road Vehicles

Pixel-level terrain understanding for off-road driving. A **DeepLabv3** network (MobileNetV3-Large, ResNet-50 or ResNet-101 backbone) labels every pixel of a camera frame as trail, grass, vegetation, obstacle, sky and so on, so an autonomous off-road vehicle can tell where it can and cannot drive.

Trained on the [Yamaha-CMU Off-Road (YCOR) dataset](https://theairlab.org/yamaha-offroad-dataset/).

![Original image, ground-truth mask and model prediction](media/resnet101_output.png)

![Input, predicted segmentation map and overlay](media/seg_overlay.png)

---

## Features

- DeepLabv3 with three selectable backbones: `mobilenetv3large`, `resnet50`, `resnet101`
- Transfer learning from torchvision's pretrained weights, with an optional auxiliary loss
- Training with per-epoch **mean IoU** tracking and best-model selection
- Inference on single images or full videos (writes an overlay `.mp4`)
- Everything is configured with YAML files, with no paths hard-coded
- **Pretrained model included** (`runs/model_v0.1.pt`, MobileNetV3-Large), so you can run inference right away

## Classes

| ID | Class | | ID | Class |
|---|---|---|---|---|
| 0 | non-traversable | | 4 | low vegetation |
| 1 | rough trail | | 5 | obstacle |
| 2 | smooth trail | | 6 | high vegetation |
| 3 | traversable grass | | 7 | sky |

## Tech stack

Python · PyTorch · torchvision (DeepLabv3) · OpenCV · NumPy · Matplotlib · PyYAML

---

## Quick start

**Requirements:** Python 3.9+ (a CUDA GPU is optional; everything also runs on CPU).

```bash
git clone https://github.com/Rishabh-Namdev/Semantic-Segmentation--for-Off-Road-Vehicles.git
cd Semantic-Segmentation--for-Off-Road-Vehicles
```

### Option A: one-command launcher

The launcher creates a virtual environment and installs everything on first run.

| | macOS / Linux | Windows |
|---|---|---|
| Install only | `bash run.sh setup` | `run.bat setup` |
| Segment an image | `bash run.sh predict photo.jpg result.png` | `run.bat predict photo.jpg result.png` |
| Segment a video | `bash run.sh video drive.mp4 out.mp4` | `run.bat video drive.mp4 out.mp4` |
| Train | `bash run.sh train` | `run.bat train` |

### Option B: manual

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Segment any image with the included pretrained model
python test.py --image path/to/photo.jpg                       # opens a window
python test.py --image path/to/photo.jpg --save media/out.png  # saves to a file

# Segment a video
python process_video.py --input path/to/drive.mp4 --output media/drive_segmented.mp4
```

---

## Training on the dataset

1. Download the **Yamaha-CMU Off-Road dataset** from <https://theairlab.org/yamaha-offroad-dataset/>.
2. Unzip it so the folders look like this:
   ```
   data/yamaha_v0/
   ├── train/iid000008/{rgb.jpg, labels.png}
   │   ...
   └── valid/...
   ```
3. Adjust `config/config.yaml` if you need to (backbone, epochs, batch size, learning rate).
4. Run:
   ```bash
   python train.py --config config/config.yaml
   ```
   The best model (by validation mean IoU) is saved to `SAVE_MODEL_PATH` (default `runs/model_new.pt`).

With the dataset in place you can also run `python test.py` (no `--image`) to compare a dataset sample against its ground-truth mask, and add `--grid` for the 4×3 comparison grid shown above.

## Configuration

| File | Used by | Key settings |
|---|---|---|
| `config/config.yaml` | `train.py`, `test.py` | `DATA_PATH`, `LOAD_MODEL_PATH`, `SAVE_MODEL_PATH`, `BACKBONE`, `NUM_EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, `IMG_HEIGHT/WIDTH` |
| `config/video_config.yaml` | `process_video.py` | `DATA_PATH` (input video), `LOAD_MODEL_PATH`, `SAVE_VIDEO` |

Command-line flags (`--image`, `--input`, `--output`, `--model`) override the config values.

---

## Project structure

```
├── config/
│   ├── config.yaml            # training / image-inference settings
│   └── video_config.yaml      # video-inference settings
├── models/
│   └── deeplab_wrapper.py     # builds / loads DeepLabv3 and runs inference
├── utils/
│   ├── dataset.py             # Yamaha-CMU dataset + dataloaders
│   ├── trainer.py             # training loop with mean-IoU tracking
│   └── utils.py               # metrics, colour maps, plotting, video helpers
├── notebooks/
│   ├── training_demo.ipynb    # original training run (with outputs)
│   └── inference_demo.ipynb   # original inference run (with outputs)
├── media/                     # result images
├── runs/model_v0.1.pt         # pretrained MobileNetV3-Large DeepLabv3 model
├── train.py                   # train a model
├── test.py                    # segment a single image
├── process_video.py           # segment a video
├── run.sh / run.bat           # one-command launchers
└── requirements.txt
```

> The notebooks are kept as a record of the original experiments. Their file paths point to the machine they were run on, so use the scripts above to reproduce the results.

## How it works

1. **Model:** torchvision's DeepLabv3 (atrous spatial pyramid pooling over a pretrained backbone). The classification head and the auxiliary head are replaced with 8-class heads.
2. **Training:** cross-entropy loss (plus 0.4 × auxiliary loss), Adam optimiser, with images resized to 544×1024 and normalised with ImageNet statistics. The weights with the best validation mean IoU are kept.
3. **Inference:** each frame is normalised and passed through the network. The arg-max class map is resized back to the frame size and drawn as a colour overlay.

## Notes

- `runs/model_v0.1.pt` stores the full model object. It loads with `weights_only=False`, so only load checkpoints you trust.
- Inference on CPU works but is slow for video. A GPU is recommended for training.

## Acknowledgements

- [Yamaha-CMU Off-Road Dataset](https://theairlab.org/yamaha-offroad-dataset/), AirLab, Carnegie Mellon University
- [DeepLabv3](https://arxiv.org/abs/1706.05587) (Chen et al.) and the [torchvision](https://pytorch.org/vision/) implementation
- Visualisation helpers adapted from [tensorflow/models: DeepLab](https://github.com/tensorflow/models/tree/master/research/deeplab)

## License

Released under the [MIT License](LICENSE).
