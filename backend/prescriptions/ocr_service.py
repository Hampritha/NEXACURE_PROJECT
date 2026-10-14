import os

import cv2
import numpy as np
import pytesseract
from PIL import Image


TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


def extract_text_from_image(image):
    """
    Extract text from a prescription image
    using preprocessing + Tesseract OCR.
    """

    # ------------------------------------------------
    # Convert uploaded image to PIL image
    # ------------------------------------------------

    if not isinstance(image, Image.Image):
        image = Image.open(image)

    image = image.convert("RGB")

    # Convert PIL -> OpenCV
    img = np.array(image)

    # RGB -> BGR
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # ------------------------------------------------
    # Convert to grayscale
    # ------------------------------------------------

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    # ------------------------------------------------
    # Resize image
    # ------------------------------------------------

    scale = 2

    gray = cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    # ------------------------------------------------
    # Improve contrast
    # ------------------------------------------------

    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    # ------------------------------------------------
    # Threshold
    # ------------------------------------------------

    processed = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    # ------------------------------------------------
    # OCR
    # ------------------------------------------------

    text = pytesseract.image_to_string(
        processed,
        config="--psm 6"
    )

    return text.strip()