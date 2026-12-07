""" Utility file containing a variety of helper functions"""

import glob
import os
import os.path as op

import torch
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from PIL import Image
import cv2


def freeze_layers(model, start: int, stop: int) -> None:
    """ Freezes the layers of a nn from start to stop indices

    Args:
        model: (torchvision.models)
            the model to use
        start: (int)
            the starting index
        stop: (int)
            the stopping index

    Returns:
        None
    """
    for name, child in model.named_children():
        if name == 'backbone':
            for i in range(start, stop):
                layer = child[str(i)].parameters()
                for parameter in layer:
                    parameter.requires_grad = False


def mean_iou(outputs: torch.Tensor, labels: torch.Tensor, num_classes: int = 8) -> torch.Tensor:
    """ Calculates the mean IoU (Jaccard index) over classes between
        predicted and ground-truth class maps. Shapes must match.

        Classes that appear in neither the prediction nor the labels are ignored.

    Args:
        outputs: (torch.Tensor)
            predicted class ids, e.g. argmax of the model output
        labels: (torch.Tensor)
            ground-truth class ids
        num_classes: (int)
            number of classes

    Returns:
        torch.Tensor (scalar)
    """
    ious = []
    for cls in range(num_classes):
        pred_c = outputs == cls
        label_c = labels == cls
        union = torch.logical_or(pred_c, label_c).sum()
        if union == 0:
            continue
        intersection = torch.logical_and(pred_c, label_c).sum()
        ious.append(intersection.float() / union.float())
    if not ious:
        return torch.tensor(0.0)
    return torch.stack(ious).mean()


def imshow(image: Image) -> None:
    """ Displays an image

    Args:
        image: (Image) the input image to display

    Returns:
        None
    """
    np_image = image.numpy()
    plt.imshow(np.transpose(np_image, (1, 2, 0)))


def label_to_color_image(label: np.ndarray) -> np.ndarray:
    """ Adds color defined by the dataset colormap to the label.
        From https://github.com/tensorflow/models/tree/master/research/deeplab

    Args:
        label: (np.ndarray)
            A 2D array with integer type, storing the segmentation label.

    Returns:
        A 2D array with floating type. The element of the array
        is the color indexed by the corresponding element in the input label
        to the CMU Yamaha dataset color map.

    Raises:
        ValueError: If label is not of rank 2 or its value is larger than color
            map maximum entry.
    """
    if len(label.shape) != 2:
        raise ValueError('Expect 2-D input label')

    colormap = create_cmu_yamaha_offroad_label_colormap()

    if np.max(label) >= len(colormap):
        raise ValueError('label value too large.')

    return colormap[label]


def create_cmu_yamaha_offroad_label_colormap() -> np.ndarray:
    """ Creates a label colormap used in CMU Yamaha Offroad
        dataset segmentation dataset.

    Returns:
        A Colormap for visualizing segmentation results.
    """
    colormap = np.zeros((256, 3), dtype=int)
    ind = np.arange(256, dtype=int)

    for shift in reversed(range(8)):
        for channel in range(3):
            colormap[:, channel] |= ((ind >> channel) & 1) << shift
        ind >>= 3

    return colormap


def vis_segmentation(image: np.ndarray, seg_map: np.ndarray, show: bool = True) -> None:
    """ Visualizes input image, segmentation map and overlay view
        From https://github.com/tensorflow/models/tree/master/research/deeplab

    Args:
        image: (np.ndarray)
            the rgb image
        seg_map: (np.ndarray)
            the mask to overlay
        show: (bool)
            call plt.show() at the end (set False to save the figure instead)

    Returns:
        None
    """
    label_names = np.asarray([
        'non-traversable', 'rough trail', 'smooth trail', 'traversable grass',
        'low vegetation', 'obstacle', 'high vegetation', 'sky'
    ])

    full_label_map = np.arange(len(label_names)).reshape(len(label_names), 1)
    full_color_map = label_to_color_image(full_label_map)

    plt.figure(figsize=(15, 5))
    grid_spec = gridspec.GridSpec(1, 4, width_ratios=[6, 6, 6, 1])

    plt.subplot(grid_spec[0])
    plt.imshow(image)
    plt.axis('off')
    plt.title('input image')

    plt.subplot(grid_spec[1])
    seg_image = label_to_color_image(seg_map).astype(np.uint8)
    plt.imshow(seg_image)
    plt.axis('off')
    plt.title('segmentation map')

    plt.subplot(grid_spec[2])
    plt.imshow(image)
    plt.imshow(seg_image, alpha=0.5)
    plt.axis('off')
    plt.title('segmentation overlay')

    unique_labels = np.unique(seg_map)
    ax = plt.subplot(grid_spec[3])
    plt.imshow(full_color_map[unique_labels].astype(np.uint8), interpolation='nearest')
    ax.yaxis.tick_right()
    plt.yticks(range(len(unique_labels)), label_names[unique_labels])
    plt.xticks([], [])
    ax.tick_params(width=0.0)
    plt.grid(False)
    if show:
        plt.show()


def draw_segmentation(image: np.ndarray, seg_map: np.ndarray) -> np.ndarray:
    """ Visualizes input image overlayed with segmentation map

    Args:
        image: (np.ndarray)
            the rgb image
        seg_map: (np.ndarray)
            the mask to overlay

    Returns:
        overlay: (np.ndarray)
            input image overlayed with segmentation map
    """
    # label_names = np.asarray([
    #     'non-traversable', 'rough trail', 'smooth trail', 'traversable grass',
    #     'low vegetation', 'obstacle', 'high vegetation', 'sky'
    # ])

    # full_label_map = np.arange(len(label_names)).reshape(len(label_names), 1)
    # full_color_map = label_to_color_image(full_label_map)
    seg_image = label_to_color_image(seg_map).astype(np.uint8)
    overlay = cv2.addWeighted(image, 0.5, seg_image, 0.5, 0)
    return overlay


def display_example_pair(image: np.ndarray, mask: np.ndarray) -> None:
    """ Visualizes input image and segmentation map. Used for visualizations.

    Args:
        image: (np.ndarray) the rgb image
        mask: (np.ndarray) the mask of the input image

    Returns:
        None
    """
    _, ax = plt.subplots(1, 2, figsize=(10, 10))
    ax[0].imshow(image)
    ax[0].axis('off')
    ax[0].set_title('Original Image')
    ax[1].imshow(mask)
    ax[1].axis('off')
    ax[1].set_title('Mask')


def vis_grid_4x3(model, data_path: str) -> None:
    """ Visualizes a grid of original, mask, and predicted mask images.
        Used to visualize the results of multiple images after running
        inference.

    Args:
        model: (torchvision.models)
            the model to use to run inference

    Returns:
        None
    """
    images = []
    pair_directories = [op.join(data_path, 'train/iid000053'),
                        op.join(data_path, 'train/iid000379'),
                        op.join(data_path, 'train/iid000827'),
                        op.join(data_path, 'train/iid001269')]
    brown = [139, 69, 19]
    dark_green = [0, 100, 0]
    forest_green = [34, 139, 34]
    sky = [0, 0, 255]
    gray = [211, 211, 211]
    red = [255, 0, 0]
    green = [0, 255, 0]
    white = [255, 255, 255]
    colors = torch.as_tensor([white, green, brown, gray, forest_green, red,
                              dark_green, sky])
    colors = (colors).numpy().astype("uint8")
    for i in range(4):
        mask = Image.open(glob.glob(op.join(pair_directories[i], '*.png'))[0])
        mask = np.array(mask.convert('RGB'))
        image = Image.open(glob.glob(op.join(pair_directories[i], '*.jpg'))[0]).convert('RGB')
        seg_map = run_inference(model, image)
        seg_map.putpalette(colors.flatten().tolist())
        seg_map = seg_map.convert('RGB')
        seg_map = np.array(seg_map)
        images = images + [image, mask, seg_map]
    plt.figure(figsize=(10, 10))
    col = ['Original', 'Mask', 'Ours']
    for i in range(len(images)):
        ax = plt.subplot(4, 3, i+1)
        if i < 3:
            ax.set_title(col[i])
        plt.imshow(images[i])
        plt.axis("off")
    plt.subplots_adjust(wspace=.01, hspace=-0.6)
    # plt.savefig('sample.png', bbox_inches=0, transparent="True",
    #             pad_inches=0)


def run_inference(model, image):
    """ Runs inference on a single image with the given model

    Args:
        model: (torchvision.models)
            the model to use
        image: (np.ndarray)
            the image to use

    Returns:
        (Image) the segmentation map predicted by the model
    """
    # apply the same transforms that were applied to input images when training the model
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = preprocess(image)
    # put the image in a batch (as expected by the model)
    input_batch = input_tensor.unsqueeze(0)
    # move the input and model to GPU for speed if available
    if torch.cuda.is_available():
        input_batch = input_batch.to('cuda')
        model.to('cuda')
    with torch.no_grad():
        output = model(input_batch)['out'][0]
    output_predictions = output.argmax(0)
    if isinstance(image, np.ndarray):
        size = (image.shape[1], image.shape[0])
    else:
        size = image.size
    # NEAREST keeps the class ids intact (other filters would blend neighbouring labels)
    return Image.fromarray(output_predictions.byte().cpu().numpy()).resize(size, Image.NEAREST)


def save_video(frames: list, outfile_path: str) -> None:
    """ Saves a list of frames to a video file.

    Args:
        frames: list
            List of frames to process into a video
        outfile_path: str
            Path to write the video to
    """
    h, w, *_ = frames[0].shape
    outfile = open_video_writer(outfile_path, w, h)
    for frame in frames:
        outfile.write(frame)
    outfile.release()


def open_video_writer(outfile_path: str, width: int, height: int, fps: float = 30) -> cv2.VideoWriter:
    """ Opens an .mp4 video writer (creates the output folder if needed) """
    out_dir = op.dirname(outfile_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    return cv2.VideoWriter(outfile_path, fourcc, fps, (width, height))
