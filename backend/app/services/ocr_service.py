# app/services/ocr_service.py

import pytesseract
from PIL import Image, ImageOps
import io
import logging
import cv2
import numpy as np
import re
import shutil

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Cross-platform Tesseract setup
# ─────────────────────────────────────────────
tesseract_path = shutil.which("tesseract")
if tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_path
    logger.info(f"Tesseract found at: {tesseract_path}")
else:
    # Windows fallback
    pytesseract.pytesseract.tesseract_cmd = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
    logger.warning("Tesseract not found via PATH, using Windows default path")

# ─────────────────────────────────────────────
# EasyOCR (handwriting fallback)
# ─────────────────────────────────────────────
try:
    import easyocr
    easy_reader       = easyocr.Reader(['en'], gpu=False)
    EASYOCR_AVAILABLE = True
    logger.info("EasyOCR loaded successfully")
except ImportError:
    EASYOCR_AVAILABLE = False
    logger.warning("EasyOCR not available. Run: pip install easyocr")

# ─────────────────────────────────────────────
# Symptom → Deficiency Map
# ─────────────────────────────────────────────
SYMPTOM_DEFICIENCY_MAP = {
    # Calcium
    'low calcium'       : 'Calcium_Def',
    'muscle cramps'     : 'Calcium_Def',
    'muscle cramp'      : 'Calcium_Def',
    'brittle nails'     : 'Calcium_Def',
    'dental problems'   : 'Calcium_Def',
    'bone tenderness'   : 'Calcium_Def',
    'tetany'            : 'Calcium_Def',
    'hypocalcemia'      : 'Calcium_Def',
    'numbness fingers'  : 'Calcium_Def',
    'tingling fingers'  : 'Calcium_Def',
    'spasms'            : 'Calcium_Def',

    # Vitamin D
    'bone pain'         : 'Vit_D_Def',
    'bone tenderness'   : 'Vit_D_Def',
    'back pain'         : 'Vit_D_Def',
    'muscle weakness'   : 'Vit_D_Def',
    'hair loss'         : 'Vit_D_Def',
    'rickets'           : 'Vit_D_Def',
    'soft bones'        : 'Vit_D_Def',
    'joint pain'        : 'Vit_D_Def',
    'low vitamin d'     : 'Vit_D_Def',
    'osteomalacia'      : 'Vit_D_Def',

    # Iron
    'low hemoglobin'    : 'Iron_Def',
    'low haemoglobin'   : 'Iron_Def',
    'low hb'            : 'Iron_Def',
    'anaemia'           : 'Iron_Def',
    'anemia'            : 'Iron_Def',
    'pale skin'         : 'Iron_Def',
    'fatigue'           : 'Iron_Def',
    'dizziness'         : 'Iron_Def',
    'weakness'          : 'Iron_Def',
    'cold hands'        : 'Iron_Def',
    'shortness of breath': 'Iron_Def',
    'feeling tired'     : 'Iron_Def',
    'loss of stamina'   : 'Iron_Def',
    'feeling weak'      : 'Iron_Def',

    # Vitamin C
    'bleeding gums'     : 'Vit_C_Def',
    'swollen gums'      : 'Vit_C_Def',
    'easy bruising'     : 'Vit_C_Def',
    'slow healing'      : 'Vit_C_Def',
    'scurvy'            : 'Vit_C_Def',

    # Vitamin K
    'bruising'          : 'Vit_K_Def',
    'excessive bleeding': 'Vit_K_Def',
    'blood clotting'    : 'Vit_K_Def',
    'nosebleed'         : 'Vit_K_Def',

    # Vitamin B12
    'numbness'          : 'Vit_B12_Def',
    'tingling'          : 'Vit_B12_Def',
    'memory loss'       : 'Vit_B12_Def',
    'mouth ulcers'      : 'Vit_B12_Def',
}

# ─────────────────────────────────────────────
# Real Words for Garble Detection
# ─────────────────────────────────────────────
REAL_WORDS = {
    'patient','has','low','high','normal','severe','mild','chronic','acute',
    'report','test','result','level','serum','blood','and','the','with','from',
    'pain','fatigue','weakness','dizziness','nausea','fever','bruising',
    'bleeding','gums','skin','bone','back','joint','muscle','cramps','nails',
    'ulcers','clotting','swollen','numbness','tingling','memory','cold',
    'hands','tired','pale','loss','stamina','breath','shortness','healing',
    'hemoglobin','haemoglobin','anaemia','anemia','rickets','vitamin',
    'calcium','iron','deficiency','ferritin','prothrombin','mcv','hb',
    'tenderness','cramp','tetany','spasms','osteomalacia','hypocalcemia',
    'tender','this',
}

# ─────────────────────────────────────────────
# OCR Corrections
# ─────────────────────────────────────────────
OCR_CORRECTIONS = {
    # Number / letter confusion
    r'(?<!\w)O(?=\d)'              : '0',
    r'(?<=\d)O(?!\w)'              : '0',
    r'(?<!\w)l(?=\d)'              : '1',
    r'(?<=\d)l(?!\w)'              : '1',
    r'(?<!\w)I(?=\d)'              : '1',
    r'(?<=\d)I(?!\w)'              : '1',
    r'(?<=\d)S(?!\w)'              : '5',

    # Medical term fixes
    r'[Ff]err?[il1]t[il1]n'            : 'Ferritin',
    r'[Hh][ae]?mo?g[l1][o0]b[il1]n'   : 'Hemoglobin',
    r'[Vv][il1]tam[il1]n\s?[Dd]\b'    : 'Vitamin D',
    r'[Vv][il1]tam[il1]n\s?[Bb]\s?12' : 'Vitamin B12',
    r'[Vv][il1]tam[il1]n\s?[Cc]\b'    : 'Vitamin C',
    r'[Vv][il1]tam[il1]n\s?[Kk]\b'    : 'Vitamin K',
    r'[Cc]a[l1]c[il1]um'              : 'Calcium',
    r'[Ss]erum\s?[Ii]r[o0]n'          : 'Serum Iron',
    r'[Pp]r[o0]thr[o0]mb[il1]n'       : 'Prothrombin',

    # Unit fixes
    r'ng[\/\\]rnL' : 'ng/mL',
    r'ng[\/\\]mL'  : 'ng/mL',
    r'g[\/\\]dL'   : 'g/dL',
    r'ug[\/\\]dL'  : 'ug/dL',
    r'pg[\/\\]rnL' : 'pg/mL',
    r'pg[\/\\]mL'  : 'pg/mL',
    r'mg[\/\\]dL'  : 'mg/dL',

    # ── Handwriting misread corrections ──────────────────────────

    # calcium variants  →  "Calectum","calclum","calcuim" etc.
    r'[Cc]alec[it][uo]m'  : 'calcium',
    r'[Cc]alect[uo]m'     : 'calcium',
    r'[Cc]alcd[Uu]m'      : 'calcium',
    r'[Cc]alcuim'         : 'calcium',
    r'[Cc]alcuom'         : 'calcium',
    r'[Cc]alciom'         : 'calcium',
    r'[Cc]alclum'         : 'calcium',
    r'[Cc]alcuum'         : 'calcium',
    r'[Cc]alc[il1]um'     : 'calcium',
    r'[Cc]a[l1]c[il1]um'  : 'calcium',

    # muscle variants  →  "muccle","mucde","musde" etc.
    r'[Mm]uccle'          : 'muscle',
    r'[Mm]ucde'           : 'muscle',
    r'[Mm]usce'           : 'muscle',
    r'[Mm]uscde'          : 'muscle',
    r'[Mm]usde'           : 'muscle',
    r'[Mm]uscie'          : 'muscle',
    r'[Mm]uscl\se'        : 'muscle',

    # cramps variants  →  "CY OLAS","crarnps","crams" etc.
    r'[Cc][Yy]\s?[Oo][Ll][Aa][Ss]' : 'cramps',
    r'[Cc][Yy]\s?[Oo][Ll][Aa][Ss]' : 'cramps',
    r'[Cc]rarnps'         : 'cramps',
    r'[Cc]raraps'         : 'cramps',
    r'[Cc]ramps'          : 'cramps',
    r'[Cc]raps'           : 'cramps',
    r'[Cc]r[ao]mps'       : 'cramps',

    # bone variants  →  "Hone","bon e","bOne" etc.
    r'\b[Hh]one\b'        : 'bone',
    r'bon\s+e\b'          : 'bone',
    r'\bbne\b'            : 'bone',
    r'\b[Bb][Oo0][Nn][Ee]\b' : 'bone',

    # tenderness variants  →  "tend xness","tenderness" etc.
    r'[Tt]end\s+xness'    : 'tenderness',
    r'[Tt]endxness'       : 'tenderness',
    r'[Tt]endemess'       : 'tenderness',
    r'[Tt]endeness'       : 'tenderness',
    r'[Tt]endorness'      : 'tenderness',

    # patient variants  →  "Patent","Pationt" etc.
    r'\b[Pp]atent\b'      : 'patient',
    r'\b[Pp]ationt\b'     : 'patient',
    r'\b[Pp]atient\b'     : 'patient',

    # fatigue variants
    r'[Ff]atique'         : 'fatigue',
    r'[Ff]atiigue'        : 'fatigue',
    r'[Ff]atiuge'         : 'fatigue',

    # bruising variants
    r'[Bb]ru[il1]s[il1]ng': 'bruising',
    r'[Bb]ruislng'        : 'bruising',

    # ONd / OND  →  "and"
    r'\b[Oo][Nn][Dd]\b'   : 'and',
    r'\b[Oo][Nn][Dd]\b'   : 'and',
}


# ─────────────────────────────────────────────
# Apply OCR Corrections
# ─────────────────────────────────────────────
def _apply_ocr_corrections(text: str) -> str:
    for pattern, replacement in OCR_CORRECTIONS.items():
        text = re.sub(pattern, replacement, text)

    # Fix split digits
    text = re.sub(r'(\d)\s+(\d)', r'\1\2', text)

    # Fix single char split from word — "calci um" → "calcium"
    text = re.sub(r'([a-zA-Z]{3,})\s([a-zA-Z]{1,2})\s', r'\1\2 ', text)

    # Remove garbage symbols
    text = re.sub(r'[|}{\\~`^@#$%]', '', text)

    # Normalize spaces and newlines
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


# ─────────────────────────────────────────────
# Garble Detection  (3-signal check)
# ─────────────────────────────────────────────
def _is_garbled(text: str) -> bool:
    """
    Old code just checked len(words) < 3 — far too weak.
    This checks 3 signals:
      1. Real word ratio  < 40%
      2. Avg word length  < 3.5
      3. Short fragments  > 45%
    Any one failing = garbled → trigger EasyOCR
    """
    if not text or len(text.strip()) < 5:
        return True

    words = re.findall(r'[a-zA-Z]+', text.lower())
    if len(words) == 0:
        return True

    real_count      = sum(1 for w in words if w in REAL_WORDS or len(w) <= 2)
    ratio           = real_count / len(words)
    avg_length      = sum(len(w) for w in words) / len(words)
    short_fragments = sum(1 for w in words if len(w) <= 2)
    short_ratio     = short_fragments / len(words)

    logger.info(
        f"OCR quality → "
        f"real_word_ratio:{ratio:.0%} | "
        f"avg_word_length:{avg_length:.1f} | "
        f"short_fragment_ratio:{short_ratio:.0%}"
    )

    is_bad_ratio     = ratio < 0.40
    is_bad_length    = avg_length < 3.5
    is_bad_fragments = short_ratio > 0.45

    if is_bad_ratio or is_bad_length or is_bad_fragments:
        logger.warning(
            f"Garble detected → "
            f"bad_ratio={is_bad_ratio} | "
            f"bad_length={is_bad_length} | "
            f"bad_fragments={is_bad_fragments}"
        )
        return True

    return False


# ─────────────────────────────────────────────
# EasyOCR Fallback (Handwriting)
# ─────────────────────────────────────────────
def _extract_with_easyocr(image: Image.Image) -> str:
    """
    Used when Tesseract produces garbled output.
    Confidence threshold = 0.4 (not 0.1 — too low accepts garbage)
    """
    if not EASYOCR_AVAILABLE:
        logger.warning("EasyOCR not installed — handwriting cannot be read")
        return ""

    logger.info("Switching to EasyOCR for handwriting...")
    img_array = np.array(image)
    results   = easy_reader.readtext(img_array)

    lines = [res[1] for res in results if res[2] > 0.4]
    text  = ' '.join(lines)

    logger.info(f"EasyOCR output: {text}")
    return text


# ─────────────────────────────────────────────
# Rule-Based Symptom Extractor
# ─────────────────────────────────────────────
def _rule_based_symptom_extract(text: str) -> list:
    """
    Scans corrected text for known symptom keywords.
    Returns deficiency column names matching your dataset.
    e.g. ['Calcium_Def', 'Vit_D_Def']

    This is the key fix — even if OCR is slightly wrong,
    corrections bring words close enough to match keywords.
    """
    text_lower = text.lower()
    detected   = []

    for symptom, deficiency in SYMPTOM_DEFICIENCY_MAP.items():
        if symptom in text_lower and deficiency not in detected:
            detected.append(deficiency)
            logger.info(f"Symptom matched: '{symptom}' → {deficiency}")

    return detected


# ─────────────────────────────────────────────
# Image Preprocessing
# ─────────────────────────────────────────────
def preprocess_image(image: Image.Image):
    # Auto rotate using EXIF
    image = ImageOps.exif_transpose(image)

    # PIL → OpenCV
    img  = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Deskew — fix tilted scans
    coords = np.column_stack(np.where(gray < 200))
    if len(coords) > 100:
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        if abs(angle) > 0.5:
            (h, w) = gray.shape
            center = (w // 2, h // 2)
            M      = cv2.getRotationMatrix2D(center, angle, 1.0)
            gray   = cv2.warpAffine(
                gray, M, (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE
            )

    # Upscale — Tesseract reads better at higher resolution
    scale = 2
    gray  = cv2.resize(
        gray, None,
        fx=scale, fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    # CLAHE — better than equalizeHist and GaussianBlur
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray  = clahe.apply(gray)

    # Bilateral filter — keeps character edges sharp
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    # Sharpen — crispens thin handwritten strokes
    kernel = np.array([[0, -1,  0],
                       [-1,  5, -1],
                       [0, -1,  0]])
    gray = cv2.filter2D(gray, -1, kernel)

    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 2
    )

    # Remove scanner speckles
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    thresh       = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_clean)

    return thresh


# ─────────────────────────────────────────────
# MAIN OCR FUNCTION
# ─────────────────────────────────────────────
def extract_text_from_image(image_bytes: bytes) -> str:
    try:
        logger.info("Starting OCR extraction")

        # Load image
        image           = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        processed_image = preprocess_image(image)

        # Tesseract config
        custom_config = r"""
            --oem 3
            --psm 6
            -l eng
            -c preserve_interword_spaces=1
        """

        # Step 1: Try Tesseract
        text         = pytesseract.image_to_string(
            processed_image,
            config=custom_config
        )
        cleaned_text = text.strip()
        logger.info(f"Tesseract raw output: {cleaned_text}")

        # Step 2: If garbled → switch to EasyOCR
        if _is_garbled(cleaned_text):
            logger.warning("Tesseract garbled — switching to EasyOCR")
            original_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            cleaned_text   = _extract_with_easyocr(original_image)
            logger.info(f"EasyOCR output: {cleaned_text}")

        # Step 3: Fix OCR character mistakes
        cleaned_text = _apply_ocr_corrections(cleaned_text)
        logger.info(f"After corrections: {cleaned_text}")

        # Step 4: Rule-based symptom detection
        # Appends [RULE_DETECTED: ...] tag used by router
        detected = _rule_based_symptom_extract(cleaned_text)
        if detected:
            tag          = f"\n[RULE_DETECTED: {','.join(detected)}]"
            cleaned_text = cleaned_text + tag
            logger.info(f"Rule-based detections: {detected}")

        logger.info(f"Final extracted text: {cleaned_text}")
        return cleaned_text

    except Exception as e:
        logger.error(f"OCR extraction failed: {e}")
        return ""