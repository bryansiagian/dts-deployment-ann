import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = 128


def prepare_image(image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR,
    )
    return np.asarray(image, dtype=np.uint8)