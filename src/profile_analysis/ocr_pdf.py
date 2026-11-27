import pymupdf
from PIL import Image
from .ocr_config import pytesseract


def ocr_pdf(pdf_path):

    extracted_text = ""

    with pymupdf.open(pdf_path) as doc:

        for page in doc:

            pix = page.get_pixmap(
                dpi=200,
                colorspace=pymupdf.csRGB,
                alpha=False
            )

            image = Image.frombytes(
                "RGB",
                [pix.width, pix.height],
                pix.samples
            )

            text = pytesseract.image_to_string(
                image,
                lang="fra+eng"
            )

            extracted_text += text + "\n"

    return extracted_text