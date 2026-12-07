""" Wrapper for torchvision DeepLabv3 models """

from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms
from torchvision.models.segmentation.deeplabv3 import DeepLabHead


# Normalisation used by the torchvision ImageNet/COCO pretrained backbones
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Number of output channels of each backbone (input to the DeepLab head)
BACKBONE_CHANNELS = {
    'resnet101': 2048,
    'resnet50': 2048,
    'mobilenetv3large': 960,
}


class DeepLabWrapper:
    """ Small helper around a torchvision DeepLabv3 model.

    It either builds a fresh DeepLabv3 model (for training) or loads a saved one
    (for inference), and exposes `process()` to turn an image into a class mask.

    Attributes:
        model: torchvision.models.segmentation.DeepLabV3
            the wrapped model
        backbone: str
            name of the backbone (mobilenetv3large, resnet50, resnet101)
        num_mask_channels: int
            number of output classes
        model_path: str
            path of a saved model to load (optional)
        input_shape: Tuple[int, int]
            (width, height) that predicted masks are resized to
        device: torch.device
            device the model runs on (GPU if available, otherwise CPU)
    """

    def __init__(self, backbone: Optional[str] = None, num_mask_channels: Optional[int] = None,
                 input_shape: Optional[Tuple[int, int]] = None, model_path: Optional[str] = None,
                 pretrained: bool = True, progress: bool = True, aux_loss: bool = True):
        """ Initializes a DeepLabWrapper object

        Args:
            backbone: which backbone to build. Options: mobilenetv3large, resnet50, resnet101
            num_mask_channels: number of classes to predict
            input_shape: (width, height) to resize predicted masks to
            model_path: path to a saved model. If given, the model is loaded instead of built
            pretrained: use torchvision's pretrained weights when building a new model
            progress: show download progress for pretrained weights
            aux_loss: build the auxiliary classifier (used with IS_INCEPTION during training)
        """
        self.model = None
        self.backbone = backbone
        self.num_mask_channels = num_mask_channels
        self.model_path = model_path
        self.input_shape = input_shape
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.preprocess_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        if self.model_path:
            self.load_model()
        else:
            self.initialize_model(pretrained, progress, aux_loss)

        if self.model is None:
            raise RuntimeError("Couldn't create model with given configuration")

        self.model.to(self.device)

    @property
    def parameters(self):
        """ Trainable parameters of the wrapped model (pass these to the optimizer) """
        return list(self.model.parameters())

    @property
    def input_width(self) -> int:
        """ Width that output masks are resized to """
        return self.input_shape[0]

    @property
    def input_height(self) -> int:
        """ Height that output masks are resized to """
        return self.input_shape[1]

    def load_model(self, eval: bool = True) -> None:
        """ Loads a full saved model (saved with `save_model`) from `self.model_path` """
        # The checkpoint stores the whole torchvision model object, so weights_only must be False
        # (newer PyTorch versions default it to True). Only load checkpoints you trust.
        self.model = torch.load(self.model_path, map_location=self.device, weights_only=False)
        if eval:
            self.model.eval()

    def save_model(self, model_path: str) -> None:
        """ Saves the full model to `model_path` """
        torch.save(self.model, model_path)

    def initialize_model(self, pretrained: bool, progress: bool, aux_loss: bool) -> None:
        """ Builds a DeepLabv3 model from torchvision with a new head for our classes """
        builders = {
            'resnet101': models.segmentation.deeplabv3_resnet101,
            'resnet50': models.segmentation.deeplabv3_resnet50,
            'mobilenetv3large': models.segmentation.deeplabv3_mobilenet_v3_large,
        }
        backbone = (self.backbone or '').lower()
        if backbone not in builders:
            raise ValueError(f"Unknown backbone '{self.backbone}'. "
                             f"Choose one of: {', '.join(builders)}")

        weights = 'DEFAULT' if pretrained else None
        model = builders[backbone](weights=weights, progress=progress, aux_loss=aux_loss)
        model.classifier = DeepLabHead(BACKBONE_CHANNELS[backbone], self.num_mask_channels)
        if aux_loss and model.aux_classifier is not None:
            # the auxiliary head must predict the same number of classes as the main head
            model.aux_classifier[-1] = torch.nn.Conv2d(
                model.aux_classifier[-1].in_channels, self.num_mask_channels, kernel_size=1)
        self.model = model

    def preprocess(self, image) -> torch.Tensor:
        """ Converts an RGB image (PIL image or HxWx3 uint8 array) to a normalised batch tensor """
        input_tensor = self.preprocess_transform(image)
        return input_tensor.unsqueeze(0).to(self.device)

    def process(self, image) -> Image.Image:
        """ Runs the model on an RGB image and returns the predicted class mask as a PIL image """
        input_batch = self.preprocess(image)
        with torch.no_grad():
            output = self.model(input_batch)['out'][0]
        output_predictions = output.argmax(0).byte().cpu().numpy()
        mask = Image.fromarray(output_predictions)
        if self.input_shape:
            mask = mask.resize((self.input_width, self.input_height), Image.NEAREST)
        return mask
