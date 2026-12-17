import torch
from typing import Any

import comfy.model_management
import comfy.utils

def _GetImageSizeAndCount(image):
    width = image.shape[2]
    height = image.shape[1]
    count = image.shape[0]
    return width, height, count

def _CreateEmptyImage(width, height, batch_size=1, color=0):
    dtype = comfy.model_management.intermediate_dtype()
    device = comfy.model_management.intermediate_device()
    r = torch.full([batch_size, height, width, 1], ((color >> 16) & 0xFF) / 0xFF, device=device, dtype=dtype)
    g = torch.full([batch_size, height, width, 1], ((color >> 8) & 0xFF) / 0xFF, device=device, dtype=dtype)
    b = torch.full([batch_size, height, width, 1], ((color) & 0xFF) / 0xFF, device=device, dtype=dtype)
    return torch.cat((r, g, b), dim=-1)

def _RepeatImageBatch(image, amount):
    s = image.repeat((amount, 1,1,1))
    return s

def _BatchImages(images: list[torch.Tensor]) -> torch.Tensor | None:
    if len(images) == 0:
        return None
    # first, get the max channels count
    max_channels = max(image.shape[-1] for image in images)
    # then, pad all images to have the same channels count
    padded_images: list[torch.Tensor] = []
    for image in images:
        if image.shape[-1] < max_channels:
            padded_images.append(torch.nn.functional.pad(image, (0,1), mode='constant', value=1.0))
        else:
            padded_images.append(image)
    # resize all images to be the same size as the first image
    resized_images: list[torch.Tensor] = []
    first_image_shape = padded_images[0].shape
    for image in padded_images:
        if image.shape[1:] != first_image_shape[1:]:
            resized_images.append(comfy.utils.common_upscale(image.movedim(-1,1), first_image_shape[2], first_image_shape[1], "bilinear", "center").movedim(1,-1))
        else:
            resized_images.append(image)
    # batch the images in the format [b, h, w, c]
    return torch.cat(resized_images, dim=0)

def _BatchTwoImages(image1, image2) -> torch.Tensor | None:
    if image1 is None or image1.shape[0] <= 0:
        return image2
    if image2 is None or image2.shape[0] <= 0:
        return image1
    return _BatchImages([image1, image2])

def _GetImageFromBatch(image, batch_index, length):
    s_in = image
    if batch_index < 0:
        batch_index += s_in.shape[0]
    batch_index = max(0, min(s_in.shape[0], batch_index))
    length = min(s_in.shape[0] - batch_index, length)
    batch_index = max(0, min(s_in.shape[0] - 1, batch_index))
    s = s_in[batch_index:batch_index + length].clone()
    return s

def _PadImage(image, count, tail_repeat = False):
    if image is None or count <= 0:
        return image
    
    image_width, image_height, image_count = _GetImageSizeAndCount(image)
    pad_image = None
    if tail_repeat:
        pad_image = _RepeatImageBatch(_GetImageFromBatch(image, -1, 1), count)
    else:
        pad_image = _CreateEmptyImage(image_width, image_height, count)
    return torch.cat((image, pad_image), dim=0)

def _FitImageCount(image, count, tail_repeat = False):
    if image is None:
        return image
    _, _, image_count = _GetImageSizeAndCount(image)
    if image_count >= count:
        return _GetImageFromBatch(image, 0, count)
    else:
        return _PadImage(image, count - image_count, tail_repeat)
