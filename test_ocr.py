from paddleocr import PaddleOCR
from PIL import Image
import numpy as np

ocr = PaddleOCR(use_angle_cls=True, lang='en')
img = Image.open('result.jpg').convert('RGB')
np_img = np.array(img)

result = ocr.predict(np_img)

# Check if result[0] is an OCRResult object and extract lines
if len(result) > 0 and hasattr(result[0], 'text_lines'):
    for line in result[0].text_lines:
        text = line.text
        conf = line.score if hasattr(line, 'score') else None
        print("Text:", text, "| Confidence:", conf)
else:
    print("No text detected.")