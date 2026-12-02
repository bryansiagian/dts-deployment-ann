import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = 32


def prepare_image(image):
    image = ImageOps.exif_transpose(image).convert("RGBA")
    fitted = ImageOps.contain(image, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), "white")
    offset = ((IMAGE_SIZE - fitted.width) // 2, (IMAGE_SIZE - fitted.height) // 2)
    canvas.paste(fitted, offset, fitted)
    return np.asarray(canvas, dtype=np.uint8)
