# NutriCheck — Complete Codebase Documentation

> **NLP-based Nutrient Deficiency Detection from Clinical Reports**
> Built with FastAPI (backend) + Vanilla JS/HTML/CSS (frontend) + BioBERT Model

---

## Project Structure

```
nutricheck/
├── backend/
│   ├── app/
│   │   ├── config.py              # App settings (Pydantic)
│   │   ├── main.py                # FastAPI entry point
│   │   ├── models/
│   │   │   └── schemas.py         # Pydantic request/response schemas
│   │   ├── routes/
│   │   │   ├── health.py          # Health check endpoint
│   │   │   └── predict.py         # Prediction endpoints (text + image)
│   │   ├── services/
│   │   │   ├── nlp_service.py     # BioBERT NLP inference engine
│   │   │   ├── ocr_service.py     # OCR extraction (Tesseract + EasyOCR)
│   │   │   └── report_parser.py   # Clinical report text parser
│   │   └── utils/
│   │       └── text_normalizer.py # Medical text OCR corrections
│   └── model/
│       ├── config.json            # BioBERT model config (7-label)
│       ├── model.safetensors      # Model weights (~433MB)
│       ├── tokenizer.json         # Tokenizer vocabulary
│       └── tokenizer_config.json  # Tokenizer settings
├── frontend/
│   ├── index.html                 # Main detector page
│   ├── dashboard.html             # Dietary Protocol Dashboard
│   ├── dashboard.js               # Dashboard logic, diet & exercise data
│   ├── dashboard.css              # Dashboard styles
│   ├── app.js                     # Frontend logic & API calls
│   ├── style.css                  # Global styles
│   └── assest/                    # (empty assets dir)
└── codebase.md                    # This file
```

---

## Backend

### `backend/app/config.py`

```python
from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    MODEL_PATH: str = Field(default="./model", description="Path to local model directory")
    MODEL_NAME: str = Field(default="dmis-lab/biobert-base-cased-v1.2", description="HuggingFace model identifier")
    MAX_LENGTH: int = Field(default=512, ge=64, le=2048)
    CONFIDENCE_THRESHOLD: float = Field(default=0.2, ge=0.0, le=1.0)  # Lowered to catch multi-deficiency cases
    APP_NAME: str = "NutriCheck API"
    DEBUG: bool = False

    # Optional: add these if you plan to scale
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False  # allows lowercase env vars too
    }

settings = Settings()
```

---

### `backend/app/main.py`

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import predict, health
from app.config import settings

app = FastAPI(
    title=settings.APP_NAME,
    description="NLP-based Nutrient Deficiency Detection from Clinical Reports",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["Health"])
app.include_router(predict.router, tags=["Prediction"])


@app.get("/")
def root():
    return {"message": "NutriCheck API is running."}
```

---

### `backend/app/models/schemas.py`

```python
from pydantic import BaseModel
from typing import List, Optional

class ReportInput(BaseModel):
    text: str
    patient_id: Optional[str] = None

class NutrientDeficiency(BaseModel):
    nutrient: str          # e.g., "Iron", "Vitamin D"
    status: str            # "deficient" | "borderline" | "normal"
    confidence: float
    evidence: List[str]    # supporting text snippets

class PredictionResponse(BaseModel):
    patient_id: Optional[str]
    deficiencies: List[NutrientDeficiency]
    summary: str
    raw_entities: List[dict]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
```

---

### `backend/app/routes/health.py`

```python
from fastapi import APIRouter
from app.models.schemas import HealthResponse
from app.services.nlp_service import nlp_service

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=nlp_service.is_ready()
    )
```

---

### `backend/app/routes/predict.py`

```python
# wherever you call your BioBERT model with the extracted text
from fastapi import APIRouter, HTTPException, UploadFile, File
from app.models.schemas import ReportInput, PredictionResponse
from app.services.nlp_service import nlp_service
from app.services.ocr_service import extract_text_from_image
import re
import logging

router = APIRouter()
logger = logging.getLogger(__name__)

# =====================================================
# TEXT NORMALIZATION (LIGHT CLEANING ONLY)
# =====================================================
def normalize_input(text: str) -> str:
    """
    Lightweight preprocessing before NLP service.
    Heavy cleaning happens inside NLPService.
    """
    text = text.lower().strip()
    replacements = {
        "hb ":   " hemoglobin ",
        "hb%":   " hemoglobin ",
        "b12":   " vitamin b12 ",
        "vit d": " vitamin d ",
        "ca ":   " calcium ",
        "fe ":   " iron ",
    }
    for wrong, correct in replacements.items():
        text = text.replace(wrong, correct)
    return text


# =====================================================
# RULE-BASED PREDICTION MERGER
# =====================================================
def get_final_predictions(extracted_text: str, model_predictions: dict) -> dict:
    """
    Merges BioBERT model output with rule-based detections.
    Rule-based wins when symptom keywords are clearly present in text.
    Called after nlp_service.predict() in the image route.
    """
    rule_detected = []

    # Parse the tag injected by ocr_service
    if '[RULE_DETECTED:' in extracted_text:
        match = re.search(r'\[RULE_DETECTED:(.+?)\]', extracted_text)
        if match:
            rule_detected = match.group(1).strip().split(',')

    # Force deficiency = 1 for every rule-matched symptom
    for deficiency in rule_detected:
        deficiency = deficiency.strip()
        if deficiency in model_predictions:
            model_predictions[deficiency] = 1
            logger.info(f"Rule override → {deficiency} = DEFICIENT")

    return model_predictions


# =====================================================
# TEXT INPUT API
# =====================================================
@router.post("/predict", response_model=PredictionResponse)
async def predict_deficiencies(payload: ReportInput):
    """
    Accept raw text and predict nutrient deficiencies.
    """
    if not nlp_service.is_ready():
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Check server logs."
        )
    if not payload.text or len(payload.text.strip()) < 20:
        raise HTTPException(
            status_code=400,
            detail="Report text is too short."
        )
    cleaned_text = normalize_input(payload.text)
    result       = nlp_service.predict(cleaned_text)

    return PredictionResponse(
        patient_id=payload.patient_id,
        deficiencies=result["deficiencies"],
        summary=result["summary"],
        raw_entities=result["raw_entities"],
    )


# =====================================================
# IMAGE OCR + PREDICTION API
# =====================================================
@router.post("/predict/image", response_model=PredictionResponse)
async def predict_from_image(
    file: UploadFile = File(...),
    patient_id: str | None = None,
):
    """
    Accept an image → OCR → NLP prediction
    """
    if not nlp_service.is_ready():
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Check server logs."
        )
    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/jpg",
        "image/webp",
    ]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG, JPG, WEBP images supported."
        )

    image_bytes = await file.read()

    # ---------------- OCR ----------------
    extracted_text = extract_text_from_image(image_bytes)

    if not extracted_text or len(extracted_text.strip()) < 20:
        raise HTTPException(
            status_code=400,
            detail="Could not extract enough text from the image."
        )

    print("\n====== OCR EXTRACTED TEXT ======")
    print(extracted_text)

    # Strip the [RULE_DETECTED:...] tag before sending to model
    # (tag is for our use only — model doesn't need to see it)
    text_for_model = re.sub(r'\[RULE_DETECTED:.+?\]', '', extracted_text).strip()
    cleaned_text   = normalize_input(text_for_model)

    # ---------------- PREDICT ----------------
    result = nlp_service.predict(cleaned_text)

    # ---------------- MERGE RULE + MODEL ----------------
    # Pass original extracted_text (with tag) + model's deficiency dict
    merged_deficiencies = get_final_predictions(
        extracted_text,          # contains [RULE_DETECTED:...] tag
        result["deficiencies"]   # BioBERT model output dict
    )

    return PredictionResponse(
        patient_id=patient_id,
        deficiencies=merged_deficiencies,   # merged result
        summary=result["summary"],
        raw_entities=result["raw_entities"],
    )
```

---

### `backend/app/services/nlp_service.py`

```python
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from app.config import settings
from app.services.report_parser import ReportParser
import logging

logger = logging.getLogger(__name__)

# ---------------- LABELS ----------------
DEFICIENCY_LABELS = {
    0: "Iron",
    1: "Calcium",
    2: "Vitamin D",
    3: "Vitamin B12",
    4: "Vitamin B",
    5: "Vitamin C",
    6: "Vitamin K"
}

# ---------------- KEYWORD BOOST ----------------
# Additive boost (+0.25 per keyword match, capped at 2 matches per deficiency)
KEYWORD_BOOST = {
    0: ["iron", "ferritin", "hemoglobin", "hgb", "hb", "anemia", "serum iron", "tibc", "haemoglobin"],
    1: ["calcium", "hypocalcemia", "serum calcium", "total calcium", "bone density", "osteoporosis"],
    2: ["vitamin d", "vit d", "25-oh", "cholecalciferol", "25-hydroxyvitamin", "rickets", "d deficiency"],
    3: ["vitamin b12", "b12", "cobalamin", "cyanocobalamin", "b-12", "megaloblastic"],
    4: ["vitamin b", "thiamine", "riboflavin", "niacin", "b6", "pyridoxine", "folate"],
    5: ["vitamin c", "ascorbic", "scurvy", "ascorbate", "petechiae", "gum bleeding", "wound healing", "c deficiency"],
    6: ["vitamin k", "phylloquinone", "menaquinone", "coagulation", "prothrombin", "pt ", "inr", "bleeding time", "clotting", "bruising", "ecchymosis", "k deficiency", "prolonged pt"],
}


# ==================================================
# NLP SERVICE
# ==================================================
class NLPService:

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.parser = ReportParser()
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._load_model()

    # ---------------- LOAD MODEL ----------------
    def _load_model(self):
        try:
            logger.info(f"Loading model from {settings.MODEL_PATH}")

            self.tokenizer = AutoTokenizer.from_pretrained(
                settings.MODEL_PATH
            )

            self.model = AutoModelForSequenceClassification.from_pretrained(
                settings.MODEL_PATH
            )

            self.model.to(self.device)
            self.model.eval()

            logger.info("Model loaded successfully.")

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.model = None

    # ---------------- READY CHECK ----------------
    def is_ready(self) -> bool:
        return self.model is not None

    # ---------------- PREDICT ----------------
    def predict(self, text: str) -> dict:

        if not self.is_ready():
            return {"error": "Model not loaded"}

        # Clean text
        cleaned = self.parser.clean(text)

        # Tokenize
        inputs = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=settings.MAX_LENGTH,
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Model inference
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.sigmoid(outputs.logits).cpu().numpy()[0]

        # ---------- KEYWORD BOOST ----------
        text_lower = cleaned.lower()
        boost = np.ones(len(DEFICIENCY_LABELS))

        for idx, keywords in KEYWORD_BOOST.items():
            for kw in keywords:
                if kw in text_lower:
                    boost[idx] += 0.5
                    break

        probs = probs * boost

        # Normalize
        if probs.sum() > 0:
            probs = probs / probs.sum()

        # ---------- MULTI DEFICIENCY ----------
        threshold = 0.30
        pred_indices = np.where(probs > threshold)[0]

        if len(pred_indices) <= 1:
            pred_indices = probs.argsort()[-2:]

        evidence_sentences = self.parser.split_into_sentences(cleaned)[:3]

        results = []
        for idx in pred_indices:
            results.append({
                "nutrient": DEFICIENCY_LABELS[int(idx)],
                "status": "deficient",
                "confidence": round(float(probs[int(idx)]), 4),
                "evidence": evidence_sentences,
            })

        raw_entities = sorted(
            [
                {
                    "nutrient": DEFICIENCY_LABELS[i],
                    "score": round(float(probs[i]), 4),
                }
                for i in range(len(DEFICIENCY_LABELS))
            ],
            key=lambda x: x["score"],
            reverse=True,
        )

        summary = self._build_summary(results, raw_entities)

        return {
            "deficiencies": results,
            "summary": summary,
            "raw_entities": raw_entities,
        }

    # ---------------- SUMMARY ----------------
    def _build_summary(self, results, raw_entities):

        if not results:
            return "No clear nutritional deficiency detected."

        nutrients = [r["nutrient"] for r in results]
        return f"Possible deficiencies detected: {', '.join(nutrients)}."


# ==================================================
# SINGLETON INSTANCE
# ==================================================
nlp_service = NLPService()
```

---

### `backend/app/services/ocr_service.py`

```python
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

# Cross-platform Tesseract setup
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

# EasyOCR (handwriting fallback)
try:
    import easyocr
    easy_reader       = easyocr.Reader(['en'], gpu=False)
    EASYOCR_AVAILABLE = True
    logger.info("EasyOCR loaded successfully")
except ImportError:
    EASYOCR_AVAILABLE = False
    logger.warning("EasyOCR not available. Run: pip install easyocr")

# Symptom -> Deficiency Map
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

# Real Words for Garble Detection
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

# OCR Corrections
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

    # Handwriting misread corrections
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

    r'[Mm]uccle'          : 'muscle',
    r'[Mm]ucde'           : 'muscle',
    r'[Mm]usce'           : 'muscle',
    r'[Mm]uscde'          : 'muscle',
    r'[Mm]usde'           : 'muscle',
    r'[Mm]uscie'          : 'muscle',
    r'[Mm]uscl\se'        : 'muscle',

    r'[Cc][Yy]\s?[Oo][Ll][Aa][Ss]' : 'cramps',
    r'[Cc]rarnps'         : 'cramps',
    r'[Cc]raraps'         : 'cramps',
    r'[Cc]ramps'          : 'cramps',
    r'[Cc]raps'           : 'cramps',
    r'[Cc]r[ao]mps'       : 'cramps',

    r'\b[Hh]one\b'        : 'bone',
    r'bon\s+e\b'          : 'bone',
    r'\bbne\b'            : 'bone',
    r'\b[Bb][Oo0][Nn][Ee]\b' : 'bone',

    r'[Tt]end\s+xness'    : 'tenderness',
    r'[Tt]endxness'       : 'tenderness',
    r'[Tt]endemess'       : 'tenderness',
    r'[Tt]endeness'       : 'tenderness',
    r'[Tt]endorness'      : 'tenderness',

    r'\b[Pp]atent\b'      : 'patient',
    r'\b[Pp]ationt\b'     : 'patient',
    r'\b[Pp]atient\b'     : 'patient',

    r'[Ff]atique'         : 'fatigue',
    r'[Ff]atiigue'        : 'fatigue',
    r'[Ff]atiuge'         : 'fatigue',

    r'[Bb]ru[il1]s[il1]ng': 'bruising',
    r'[Bb]ruislng'        : 'bruising',

    r'\b[Oo][Nn][Dd]\b'   : 'and',
}


def _apply_ocr_corrections(text: str) -> str:
    for pattern, replacement in OCR_CORRECTIONS.items():
        text = re.sub(pattern, replacement, text)

    # Fix split digits
    text = re.sub(r'(\d)\s+(\d)', r'\1\2', text)

    # Fix single char split from word
    text = re.sub(r'([a-zA-Z]{3,})\s([a-zA-Z]{1,2})\s', r'\1\2 ', text)

    # Remove garbage symbols
    text = re.sub(r'[|}{\\~`^@#$%]', '', text)

    # Normalize spaces and newlines
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def _is_garbled(text: str) -> bool:
    """
    3-signal garble check:
      1. Real word ratio  < 40%
      2. Avg word length  < 3.5
      3. Short fragments  > 45%
    Any one failing = garbled -> trigger EasyOCR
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
        f"OCR quality -> "
        f"real_word_ratio:{ratio:.0%} | "
        f"avg_word_length:{avg_length:.1f} | "
        f"short_fragment_ratio:{short_ratio:.0%}"
    )

    is_bad_ratio     = ratio < 0.40
    is_bad_length    = avg_length < 3.5
    is_bad_fragments = short_ratio > 0.45

    if is_bad_ratio or is_bad_length or is_bad_fragments:
        logger.warning(
            f"Garble detected -> "
            f"bad_ratio={is_bad_ratio} | "
            f"bad_length={is_bad_length} | "
            f"bad_fragments={is_bad_fragments}"
        )
        return True

    return False


def _extract_with_easyocr(image: Image.Image) -> str:
    """
    Used when Tesseract produces garbled output.
    Confidence threshold = 0.4
    """
    if not EASYOCR_AVAILABLE:
        logger.warning("EasyOCR not installed - handwriting cannot be read")
        return ""

    logger.info("Switching to EasyOCR for handwriting...")
    img_array = np.array(image)
    results   = easy_reader.readtext(img_array)

    lines = [res[1] for res in results if res[2] > 0.4]
    text  = ' '.join(lines)

    logger.info(f"EasyOCR output: {text}")
    return text


def _rule_based_symptom_extract(text: str) -> list:
    """
    Scans corrected text for known symptom keywords.
    Returns deficiency column names matching your dataset.
    """
    text_lower = text.lower()
    detected   = []

    for symptom, deficiency in SYMPTOM_DEFICIENCY_MAP.items():
        if symptom in text_lower and deficiency not in detected:
            detected.append(deficiency)
            logger.info(f"Symptom matched: '{symptom}' -> {deficiency}")

    return detected


def preprocess_image(image: Image.Image):
    # Auto rotate using EXIF
    image = ImageOps.exif_transpose(image)

    # PIL -> OpenCV
    img  = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Deskew - fix tilted scans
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

    # Upscale
    scale = 2
    gray  = cv2.resize(
        gray, None,
        fx=scale, fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray  = clahe.apply(gray)

    # Bilateral filter
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    # Sharpen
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


# MAIN OCR FUNCTION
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

        # Step 2: If garbled -> switch to EasyOCR
        if _is_garbled(cleaned_text):
            logger.warning("Tesseract garbled - switching to EasyOCR")
            original_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            cleaned_text   = _extract_with_easyocr(original_image)
            logger.info(f"EasyOCR output: {cleaned_text}")

        # Step 3: Fix OCR character mistakes
        cleaned_text = _apply_ocr_corrections(cleaned_text)
        logger.info(f"After corrections: {cleaned_text}")

        # Step 4: Rule-based symptom detection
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
```

---

### `backend/app/services/report_parser.py`

```python
import re

class ReportParser:
    """Cleans and normalizes raw clinical/health report text."""

    NUTRIENT_ALIASES = {
        "iron": ["iron", "ferritin", "serum iron", "fe", "hemoglobin", "hgb", "hb"],
        "vitamin_d": ["vitamin d", "vit d", "25-oh", "cholecalciferol", "25-hydroxyvitamin"],
        "vitamin_b12": ["vitamin b12", "vit b12", "cobalamin", "b-12", "cyanocobalamin"],
        "calcium": ["calcium", "ca", "serum calcium", "total calcium"],
    }

    def clean(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s\.\,\:\;\-\/\(\)]", "", text)
        return text.strip()

    def split_into_sentences(self, text: str) -> list[str]:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    def find_nutrient_mentions(self, text: str) -> dict:
        """Returns dict of nutrient -> list of sentence indices mentioning it."""
        sentences = self.split_into_sentences(text)
        mentions = {k: [] for k in self.NUTRIENT_ALIASES}

        for idx, sentence in enumerate(sentences):
            for nutrient, aliases in self.NUTRIENT_ALIASES.items():
                if any(alias in sentence for alias in aliases):
                    mentions[nutrient].append((idx, sentence))

        return mentions, sentences
```

---

### `backend/app/utils/text_normalizer.py`

```python
def normalize_medical_text(text: str) -> str:
    """
    Fix common OCR spelling mistakes in medical reports
    """

    corrections = {
        "hemgoblin": "hemoglobin",
        "hemoblobin": "hemoglobin",
        "vitarnin": "vitamin",
        "vit d": "vitamin d",
        "vit b12": "vitamin b12",
        "ferrltin": "ferritin",
        "calclum": "calcium",
        "ir0n": "iron",
        "b-12": "vitamin b12",
        "vltamin": "vitamin",
        "serurn": "serum",
    }

    text = text.lower()

    for wrong, correct in corrections.items():
        text = text.replace(wrong, correct)

    return text


def table_to_sentence(text: str) -> str:
    """
    Convert OCR tables into readable sentences
    """
    return text.replace("\n", ". ")
```

---

### `backend/model/config.json`

```json
{
  "architectures": ["BertForSequenceClassification"],
  "hidden_size": 768,
  "num_attention_heads": 12,
  "num_hidden_layers": 12,
  "vocab_size": 28996,
  "model_type": "bert",
  "problem_type": "multi_label_classification",
  "id2label": {
    "0": "LABEL_0", "1": "LABEL_1", "2": "LABEL_2",
    "3": "LABEL_3", "4": "LABEL_4", "5": "LABEL_5", "6": "LABEL_6"
  }
}
```

> **Note:** `model.safetensors` (~433MB) and `tokenizer.json` (~669KB) are binary files not included here.

---

### `backend/model/tokenizer_config.json`

```json
{
  "cls_token": "[CLS]",
  "do_lower_case": false,
  "mask_token": "[MASK]",
  "pad_token": "[PAD]",
  "sep_token": "[SEP]",
  "tokenizer_class": "BertTokenizer",
  "unk_token": "[UNK]"
}
```

---

## Frontend

### `frontend/index.html`

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>NutriCheck — Deficiency Detector</title>
  <link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap" rel="stylesheet"/>

  <style>
    :root {
      --bg-body: #f8fafc;
      --bg-card: #ffffff;
      --text-primary: #1e293b;
      --text-secondary: #64748b;
      --accent: #10b981;
      --border: #e2e8f0;
      --input-bg: #f7f7fd;
    }

    body { background-color: var(--bg-body); color: var(--text-primary); font-family: 'DM Mono', monospace; margin: 0; line-height: 1.6; }
    .container { max-width: 960px; margin: 0 auto; padding: 0 24px 80px; }

    /* HEADER */
    header {
      display: flex; align-items: center; justify-content: space-between;
      padding: 28px 0 20px; border-bottom: 1px solid var(--border);
      margin-bottom: 40px;
    }
    .logo-text { font-family: 'Syne', sans-serif; font-size: 1.4rem; font-weight: 800; }
    .logo-text span { color: var(--accent); }

    .header-controls { display: flex; align-items: center; gap: 15px; }
    .status-badge { display: flex; align-items: center; gap: 8px; font-size: 0.75rem; color: var(--text-secondary); }
    .status-dot { width: 8px; height: 8px; border-radius: 50%; background: #cbd5e1; }
    .status-dot.online { background: var(--accent); box-shadow: 0 0 8px var(--accent); }
    .status-dot.offline { background: #ef4444; }

    /* TOP BUTTONS */
    .top-nav-btn {
      background: white; border: 1.5px solid var(--border);
      color: var(--text-primary); font-family: 'DM Mono', monospace;
      font-size: 0.8rem; padding: 8px 14px; border-radius: 8px;
      cursor: pointer; transition: 0.2s; font-weight: 600;
      display: flex; align-items: center; gap: 6px;
    }
    .top-nav-btn:hover { border-color: var(--accent); color: var(--accent); }

    /* HERO */
    .hero { padding: 20px 0 40px; }
    h1 { 
      font-family: 'Syne', sans-serif; 
      font-size: clamp(3.2rem, 9vw, 4.8rem); 
      font-weight: 800; line-height: 0.95; letter-spacing: -0.05em; margin: 0; 
    }
    .highlight { color: var(--accent); }
    .hero-description { margin-top: 24px; color: #5e5e7a; font-size: 1.1rem; max-width: 620px; }

    /* TABS */
    .tabs {
      display: inline-flex; background: white; padding: 6px; border-radius: 14px;
      box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05); border: 1px solid var(--border);
      margin-bottom: 35px;
    }
    .tab {
      padding: 12px 24px; border: none; background: transparent; border-radius: 10px;
      cursor: pointer; font-family: 'DM Mono', monospace; font-weight: 600;
      color: var(--text-secondary); display: flex; align-items: center; gap: 10px; transition: 0.3s;
    }
    .tab.active { background: var(--accent); color: white; box-shadow: 0 4px 12px rgba(16, 185, 129, 0.25); }

    .panel { display: none; }
    .panel.active { display: block; }

    /* CARDS */
    .card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 18px; padding: 35px; box-shadow: 0 10px 25px rgba(0,0,0,0.03); }
    .card-label { font-size: 0.75rem; letter-spacing: 0.15em; color: var(--accent); text-transform: uppercase; margin-bottom: 20px; font-weight: 700; }

    textarea {
      width: 100%; min-height: 220px; padding: 24px; background-color: var(--input-bg);
      border: 1.5px solid #e2e2f0; border-radius: 16px; color: #4b4b66;
      font-family: 'DM Mono', monospace; font-size: 1rem; line-height: 1.8;
      resize: none; margin-bottom: 24px; outline: none; box-sizing: border-box;
    }
    
    input[type="text"] {
      width: 100%; padding: 18px 24px; background: var(--input-bg); border: 1.5px solid #e2e2f0;
      border-radius: 12px; margin-bottom: 24px; font-family: inherit; font-size: 0.95rem; box-sizing: border-box;
    }

    .upload-zone {
      border: 2px dashed var(--accent); background-color: #f8fafc; border-radius: 20px;
      padding: 65px 20px; text-align: center; cursor: pointer; transition: 0.2s; margin-bottom: 24px;
    }
    .upload-zone h3 { font-family: 'Syne', sans-serif; font-size: 1.3rem; margin: 15px 0 5px; }
    .upload-icon { width: 55px; height: 55px; margin: 0 auto; opacity: 0.8; }
    .preview-img { max-width: 100%; border-radius: 12px; margin-top: 20px; display: none; }

    .btn { width: 100%; padding: 18px; background: var(--text-primary); color: white; border: none; border-radius: 12px; font-family: 'Syne', sans-serif; font-weight: 700; cursor: pointer; font-size: 1.1rem; }
    .btn:disabled { background: #cbd5e1; cursor: not-allowed; }

    /* OVERLAYS */
    .overlay { display: none; position: fixed; inset: 0; background: white; z-index: 2000; overflow-y: auto; }
    .overlay.active { display: block; }
    .conf-container { max-width: 960px; margin: 0 auto; padding: 50px 24px; }
    .conf-heading { font-family: 'Syne', sans-serif; font-size: clamp(3rem, 7vw, 4rem); font-weight: 800; line-height: 1; letter-spacing: -0.04em; margin-bottom: 40px; }
    .back-btn { background: #f1f5f9; border: 1.5px solid var(--border); padding: 10px 22px; border-radius: 8px; cursor: pointer; font-family: inherit; font-weight: 600; }

    #errorBox { display: none; padding: 18px; background: #fef2f2; color: #ef4444; border-radius: 10px; margin-top: 25px; border: 1px solid #fee2e2; }
    footer { border-top: 1px solid var(--border); padding: 30px 0; margin-top: 80px; display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--text-secondary); }
  </style>
</head>
<body>

<div class="container">
  <header>
    <div class="logo-text">Nutri<span>Check</span></div>
    <div class="header-controls">
      <div class="status-badge">
        <div class="status-dot" id="statusDot"></div>
        <span id="statusText">checking...</span>
      </div>
      <button class="top-nav-btn" onclick="openConfidence()">📊 Confidence</button>
      <button class="top-nav-btn" onclick="openDiet()">🥗 Diet Plan</button>
    </div>
  </header>

  <div class="hero">
    <h1>Detect Nutrient<br><span class="highlight">Deficiencies</span></h1>
    <p class="hero-description">Upload a medical report image or paste clinical text. </p>
  </div>

  <div class="tabs">
    <button class="tab active" onclick="switchTab('text')">📝 Text Report</button>
    <button class="tab" onclick="switchTab('image')">🖼️ Image Upload</button>
  </div>

  <div class="panel active" id="panel-text">
    <div class="card">
      <div class="card-label">Clinical Data Input</div>
      <textarea id="reportText" placeholder="Paste report text here...&#10;&#10;Example: Patient shows low hemoglobin levels. Ferritin is below normal range..."></textarea>
      <input type="text" id="patientIdText" placeholder="Patient ID (optional)"/>
      <button class="btn" id="btnText" onclick="predictText()">
        <span class="btn-text">Analyze Report →</span>
      </button>
    </div>
  </div>

  <div class="panel" id="panel-image">
    <div class="card">
      <div class="card-label">Image Processor</div>
      <div class="upload-zone" onclick="document.getElementById('imageFile').click()">
        <input type="file" id="imageFile" accept="image/*" onchange="handleFileSelect(event)" hidden/>
        <svg class="upload-icon" viewBox="0 0 24 24" fill="none" stroke="#3b82f6" stroke-width="1.5">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
          <polyline points="14 2 14 8 20 8"></polyline>
          <line x1="16" y2="13" x2="8" y1="13"></line>
        </svg>
        <h3>Drop your report image here</h3>
        <p>Supports JPEG, PNG, WEBP — max 10MB</p>
        <img class="preview-img" id="previewImg" src="" alt="Preview"/>
      </div>
      <input type="text" id="patientIdImage" placeholder="Patient ID (optional)"/>
      <button class="btn" id="btnImage" onclick="predictImage()" disabled>
        <span class="btn-text">Extract & Analyze →</span>
      </button>
    </div>
  </div>

  <div id="errorBox"></div>
  <div id="results"></div>

  <footer>
    <span>NutriCheck Research v1.0 — Secunderabad, IN</span>
    <span id="footerTime"></span>
  </footer>
</div>

<div id="confidenceOverlay" class="overlay">
  <div class="conf-container">
    <header style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 40px; border-bottom: 1px solid #eee; padding-bottom: 20px;">
      <div class="logo-text">Nutri<span>Check</span></div>
      <button class="back-btn" onclick="closeOverlay('confidenceOverlay')">← Back</button>
    </header>
    <h1 class="conf-heading">Prediction <span style="color: var(--accent)">Confidence</span></h1>
    <div id="confPageContent"></div>
  </div>
</div>

<div id="dietOverlay" class="overlay">
  <div class="conf-container">
    <header style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 40px; border-bottom: 1px solid #eee; padding-bottom: 20px;">
      <div class="logo-text">Nutri<span>Check</span></div>
      <button class="back-btn" onclick="closeOverlay('dietOverlay')">← Back</button>
    </header>
    <h1 class="conf-heading">Dietary <span style="color: var(--accent)">Recovery</span> Plan</h1>
    <p class="hero-description" style="margin-bottom: 40px;">Suggested food sources to help overcome identified nutrient gaps.</p>
    <div id="dietPageContent"></div>
  </div>
</div>

<script src="app.js"></script>
</body>
</html>
```

---

### `frontend/app.js`

```javascript
const API = 'http://127.0.0.1:8000';

const foodDatabase = {
  "Iron": ["Spinach", "Red Meat", "Lentils", "Pumpkin Seeds", "Quinoa"],
  "Vitamin B12": ["Shellfish", "Beef", "Eggs", "Dairy Products", "Fortified Cereals"],
  "Vitamin D": ["Fatty Fish (Salmon)", "Egg Yolks", "Mushrooms", "Fortified Milk"],
  "Calcium": ["Yogurt", "Cheese", "Sardines", "Almonds", "Leafy Greens"],
  "Hemoglobin": ["Beetroot", "Pomegranate", "Apples", "Dates", "Legumes"],
  "Zinc": ["Oysters", "Chickpeas", "Cashews", "Dark Chocolate"],
  "Ferritin": ["Liver", "Beans", "Tofu", "Whole Grains"],
  "Vitamin B":["Whole grains","Eggs","Dairy products","Nuts and seeds","Legumes"],
  "Vitamin C": ["Oranges", "Lemons", "Strawberries", "Bell peppers", "Broccoli"],
  "Vitamin K": ["Spinach", "Kale", "Broccoli", "Cabbage", "Green beans"]
};

// Health Check
async function checkHealth() {
  try {
    const res = await fetch(`${API}/health`);
    const data = await res.json();
    const dot = document.getElementById('statusDot');
    if (dot && data.model_loaded) dot.className = 'status-dot online';
  } catch {
    const dot = document.getElementById('statusDot');
    if(dot) dot.className = 'status-dot offline';
  }
}
checkHealth();
setInterval(checkHealth, 15000);

// Navigation
function switchTab(tab) {
  document.querySelectorAll('.tab').forEach(t => {
    const isText = t.innerText.toLowerCase().includes('text');
    t.classList.toggle('active', (isText && tab === 'text') || (!isText && tab === 'image'));
  });
  document.getElementById('panel-text').classList.toggle('active', tab === 'text');
  document.getElementById('panel-image').classList.toggle('active', tab === 'image');
  clearResults();
}

function handleFileSelect(e) {
  const file = e.target.files[0];
  if (!file) return;
  const preview = document.getElementById('previewImg');
  if (preview) { preview.src = URL.createObjectURL(file); preview.style.display = 'block'; }
  document.getElementById('btnImage').disabled = false;
}

// Prediction
async function predictText() {
  const text = document.getElementById('reportText').value.trim();
  if (text.length < 20) { showError("Enter at least 20 chars."); return; }
  setLoading('btnText', true);
  clearResults();
  try {
    const res = await fetch(`${API}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, patient_id: document.getElementById('patientIdText').value })
    });
    const data = await res.json();
    saveResults(data);
    renderResults(data);
  } catch (err) { showError(err.message); }
  finally { setLoading('btnText', false); }
}

async function predictImage() {
  const file = document.getElementById('imageFile').files[0];
  if (!file) return;
  setLoading('btnImage', true);
  clearResults();
  try {
    const fd = new FormData();
    fd.append('file', file);
    const pid = document.getElementById('patientIdImage').value;
    if(pid) fd.append('patient_id', pid);
    const res = await fetch(`${API}/predict/image`, { method: 'POST', body: fd });
    const data = await res.json();
    saveResults(data);
    renderResults(data);
  } catch (err) { showError(err.message); }
  finally { setLoading('btnImage', false); }
}

// Rendering Summary
function renderResults(data) {
  const container = document.getElementById('results');
  container.innerHTML = `
    <div style="margin-top:40px; border-top:1px solid #e2e8f0; padding-top:30px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
      <h2 style="font-family:'Syne';">Results Summary</h2>
      <div style="display:flex; gap:10px;">
        <button onclick="openConfidence()" style="background:#f1f5f9; border:1px solid #cbd5e1; color:#1e293b; padding:10px 20px; border-radius:10px; cursor:pointer; font-family:'DM Mono'; font-weight:600; font-size:0.9rem;">📊 Confidence</button>
        <button onclick="openDiet()" style="background:#10b981; border:none; color:white; padding:10px 20px; border-radius:10px; cursor:pointer; font-family:'DM Mono'; font-weight:600; font-size:0.9rem;">🥗 Dietary Plan</button>
      </div>
    </div>
    <div style="background:#f0fdf4; padding:25px; border-radius:16px; border-left:6px solid #10b981; margin-top:24px;">
      <p style="font-size:1.05rem; line-height:1.7; color:#1e293b;">${data.summary}</p>
    </div>
  `;
}

// Overlay Logic
function openConfidence() {
  const raw = sessionStorage.getItem('nutricheck_results');
  const content = document.getElementById('confPageContent');
  if (!raw) {
    content.innerHTML = `<div style="text-align:center; padding:50px;">Analyze a report first to see confidence data.</div>`;
    document.getElementById('confidenceOverlay').classList.add('active');
    return;
  }
  const data = JSON.parse(raw);
  let html = `<div style="display:grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap:25px;">`;
  data.deficiencies.forEach(d => {
    const conf = Math.round(d.confidence * 100);
    const color = conf >= 75 ? '#10b981' : conf >= 50 ? '#f59e0b' : '#ef4444';
    html += `
      <div style="background:white; border:1px solid #e2e8f0; border-top:5px solid ${color}; padding:25px; border-radius:18px; text-align:center;">
        <div style="font-family:'Syne'; font-weight:700; font-size:1.1rem; color:#1e293b;">${d.nutrient}</div>
        <div style="font-size:0.75rem; color:#64748b; margin-bottom:15px;">● ${d.status.toUpperCase()}</div>
        <div style="position:relative; height:90px; display:flex; align-items:center; justify-content:center;">
          <svg viewBox="0 0 120 70" width="130">
            <path d="M 14 60 A 46 46 0 0 1 106 60" fill="none" stroke="#f1f5f9" stroke-width="10" stroke-linecap="round"/>
            <path d="M 14 60 A 46 46 0 0 1 106 60" fill="none" stroke="${color}" stroke-width="10" stroke-linecap="round" 
                  stroke-dasharray="144" stroke-dashoffset="${144 - (144 * d.confidence)}" style="transition:1.5s;"/>
          </svg>
          <div style="position:absolute; top:40px; font-family:'Syne'; font-weight:800; font-size:1.6rem; color:${color};">${conf}%</div>
        </div>
      </div>`;
  });
  content.innerHTML = html + `</div>`;
  document.getElementById('confidenceOverlay').classList.add('active');
  document.body.style.overflow = 'hidden';
}

function openDiet() {
  const raw = sessionStorage.getItem('nutricheck_results');
  const content = document.getElementById('dietPageContent');
  if (!raw) {
    content.innerHTML = `<div style="text-align:center; padding:50px;">Analyze a report first to see dietary recommendations.</div>`;
    document.getElementById('dietOverlay').classList.add('active');
    return;
  }
  const data = JSON.parse(raw);
  const defs = data.deficiencies || [];
  let html = `<div style="display:grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap:25px;">`;
  defs.forEach(d => {
    const foods = foodDatabase[d.nutrient] || ["Consult a nutritionist for specific sources."];
    html += `
      <div style="background:white; border:1px solid #e2e8f0; padding:30px; border-radius:20px;">
        <h3 style="font-family:'Syne'; margin-bottom:15px; font-size:1.3rem;">For ${d.nutrient}</h3>
        <ul style="list-style:none; padding:0;">
          ${foods.map(f => `<li style="padding:8px 0; border-bottom:1px solid #f1f5f9; color:#1e293b;">✔ ${f}</li>`).join('')}
        </ul>
      </div>`;
  });
  content.innerHTML = html + `</div>`;
  document.getElementById('dietOverlay').classList.add('active');
  document.body.style.overflow = 'hidden';
}

function closeOverlay(id) { document.getElementById(id).classList.remove('active'); document.body.style.overflow = ''; }
function saveResults(d) { sessionStorage.setItem('nutricheck_results', JSON.stringify(d)); }
function setLoading(id, load) { document.getElementById(id).disabled = load; }
function showError(m) { const b = document.getElementById('errorBox'); b.style.display='block'; b.textContent=m; }
function clearResults() { document.getElementById('results').innerHTML=''; document.getElementById('errorBox').style.display='none'; }

const footerTime = document.getElementById('footerTime');
if(footerTime) footerTime.textContent = new Date().toLocaleString();
```

---

### `frontend/style.css`

```css
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
  --bg: #fefeff;
  --surface: #ffffff;
  --surface2: #f4f4f8;
  --border: #e0e0ec;
  --accent: #7fff6e;
  --accent2: #4fc3f7;
  --accent3: #ff6b6b;
  --text: #000000;
  --muted: #52527a;
  --font-display: 'Syne', sans-serif;
  --font-mono: 'DM Mono', monospace;
}

html { scroll-behavior: smooth; }

body {
  background: var(--bg);
  color: var(--text);
  font-family: var(--font-display);
  min-height: 100vh;
  overflow-x: hidden;
}

body::before {
  content: '';
  position: fixed;
  inset: 0;
  background-image:
    linear-gradient(rgba(127,255,110,0.05) 1px, transparent 1px),
    linear-gradient(90deg, rgba(127,255,110,0.05) 1px, transparent 1px);
  background-size: 40px 40px;
  pointer-events: none;
  z-index: 0;
}

body::after {
  content: '';
  position: fixed;
  top: -200px;
  right: -200px;
  width: 600px;
  height: 600px;
  background: radial-gradient(circle, rgba(127,255,110,0.08) 0%, transparent 70%);
  pointer-events: none;
  z-index: 0;
}

.container {
  max-width: 900px;
  margin: 0 auto;
  padding: 0 24px;
  position: relative;
  z-index: 1;
}

/* HEADER */
header {
  padding: 40px 0 20px;
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.logo { display: flex; align-items: center; gap: 12px; }

.logo-icon {
  width: 36px; height: 36px;
  background: var(--accent);
  border-radius: 8px;
  display: flex; align-items: center; justify-content: center;
  font-size: 18px;
}

.logo-text { font-size: 20px; font-weight: 800; letter-spacing: -0.5px; color: var(--text); }
.logo-text span { color: #22a810; }

/* STATUS BADGE */
.status-badge {
  display: flex;
  align-items: center;
  gap: 8px;
  font-family: var(--font-mono);
  font-size: 14px;
  color: #222;
  background: #ffffff;
  border: 1px solid #d0d0e0;
  padding: 6px 14px;
  border-radius: 999px;
  box-shadow: 0 1px 6px rgba(0,0,0,0.07);
}

#statusText { color: #222; }

.status-dot {
  width: 7px; height: 7px;
  border-radius: 50%;
  background: var(--muted);
  transition: background 0.3s;
  flex-shrink: 0;
}

.status-dot.online {
  background: #22c55e;
  box-shadow: 0 0 8px #22c55e;
  animation: pulse 2s infinite;
}
.status-dot.offline { background: var(--accent3); }

@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.4; }
}

/* HERO */
.hero { padding: 60px 0 50px; animation: fadeUp 0.6s ease both; }

.hero-tag {
  font-family: var(--font-mono);
  font-size: 13px;
  color: #22a810;
  letter-spacing: 2px;
  text-transform: uppercase;
  margin-bottom: 20px;
}

.hero h1 {
  font-size: clamp(36px, 6vw, 64px);
  font-weight: 800;
  line-height: 1.05;
  letter-spacing: -2px;
  margin-bottom: 20px;
  color: #000000;
}

.hero h1 .highlight { color: #22a810; }

.hero p {
  font-size: 20px;
  color: var(--muted);
  max-width: 560px;
  line-height: 1.7;
  font-weight: 400;
}

/* TABS */
.tabs {
  display: flex;
  gap: 4px;
  background: #ffffff;
  border: 1px solid #d0d0e0;
  border-radius: 12px;
  padding: 4px;
  margin-bottom: 28px;
  width: fit-content;
  animation: fadeUp 0.6s 0.1s ease both;
  box-shadow: 0 1px 6px rgba(0,0,0,0.06);
}

.tab {
  padding: 10px 24px;
  border-radius: 9px;
  font-family: var(--font-display);
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
  border: none;
  background: transparent;
  color: var(--muted);
  transition: all 0.2s;
}

.tab.active {
  background: var(--accent);
  color: #0a0a0f;
  box-shadow: 0 2px 8px rgba(127,255,110,0.25);
}

.tab:hover:not(.active) {
  background: #f0f0f5;
  color: var(--text);
}

/* PANELS */
.panel { display: none; animation: fadeUp 0.3s ease both; }
.panel.active { display: block; }

/* CARD */
.card {
  background: #ffffff;
  border: 1px solid #d8d8ec;
  border-radius: 16px;
  padding: 28px;
  margin-bottom: 20px;
  animation: fadeUp 0.6s 0.15s ease both;
  box-shadow: 0 2px 12px rgba(0,0,0,0.05);
}

.card-label {
  font-family: var(--font-mono);
  font-size: 13px;
  color: #22a810;
  letter-spacing: 1.5px;
  text-transform: uppercase;
  margin-bottom: 14px;
}

textarea {
  width: 100%;
  background: #f7f7fb;
  border: 1px solid #d8d8ec;
  border-radius: 10px;
  color: #111;
  font-family: var(--font-mono);
  font-size: 15px;
  line-height: 1.7;
  padding: 16px;
  resize: vertical;
  min-height: 160px;
  outline: none;
  transition: border-color 0.2s, box-shadow 0.2s;
}

textarea:focus {
  border-color: #7fff6e;
  box-shadow: 0 0 0 3px rgba(127,255,110,0.12);
}
textarea::placeholder { color: var(--muted); }

.patient-id-row {
  display: flex;
  gap: 12px;
  margin-top: 14px;
  align-items: center;
}

.patient-id-row input {
  flex: 1;
  background: #f7f7fb;
  border: 1px solid #d8d8ec;
  border-radius: 10px;
  color: #111;
  font-family: var(--font-mono);
  font-size: 15px;
  padding: 12px 16px;
  outline: none;
  transition: border-color 0.2s, box-shadow 0.2s;
}

.patient-id-row input:focus {
  border-color: var(--accent2);
  box-shadow: 0 0 0 3px rgba(79,195,247,0.10);
}
.patient-id-row input::placeholder { color: var(--muted); }

/* UPLOAD ZONE */
.upload-zone {
  border: 2px dashed #d0d0e8;
  border-radius: 14px;
  padding: 50px 24px;
  text-align: center;
  cursor: pointer;
  transition: all 0.2s;
  background: #f7f7fb;
  position: relative;
}

.upload-zone:hover,
.upload-zone.dragover {
  border-color: #7fff6e;
  background: rgba(127,255,110,0.04);
}

.upload-zone input[type="file"] {
  position: absolute;
  inset: 0;
  opacity: 0;
  cursor: pointer;
  width: 100%;
  height: 100%;
}

.upload-icon { font-size: 40px; margin-bottom: 14px; }

.upload-zone h3 { font-size: 16px; font-weight: 700; margin-bottom: 6px; color: #111; }
.upload-zone p  { font-size: 15px; color: var(--muted); font-family: var(--font-mono); }

.preview-img {
  max-width: 100%; max-height: 280px;
  border-radius: 10px; object-fit: contain;
  display: none; margin: 16px auto 0;
}

/* BUTTON */
.btn {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  padding: 14px 32px;
  background: var(--accent);
  color: #0a0a0f;
  border: none;
  border-radius: 10px;
  font-family: var(--font-display);
  font-size: 15px;
  font-weight: 700;
  cursor: pointer;
  transition: all 0.2s;
  width: 100%;
  justify-content: center;
  margin-top: 16px;
}

.btn:hover {
  background: #9fffb0;
  transform: translateY(-1px);
  box-shadow: 0 8px 24px rgba(127,255,110,0.25);
}

.btn:active { transform: translateY(0); }
.btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

.btn .spinner {
  width: 16px; height: 16px;
  border: 2px solid rgba(0,0,0,0.2);
  border-top-color: #0a0a0f;
  border-radius: 50%;
  animation: spin 0.7s linear infinite;
  display: none;
}

.btn.loading .spinner { display: block; }
.btn.loading .btn-text { opacity: 0.7; }

@keyframes spin { to { transform: rotate(360deg); } }

/* RESULTS */
#results { animation: fadeUp 0.4s ease both; }

.result-header {
  display: flex; align-items: center; justify-content: space-between;
  margin-bottom: 20px;
}

.result-header h2 { font-size: 22px; font-weight: 800; letter-spacing: -0.5px; color: #000; }

.result-meta {
  font-family: var(--font-mono);
  font-size: 13px;
  color: var(--muted);
}

/* SUMMARY */
.summary-card {
  background: #ffffff;
  border: 1px solid rgba(127,255,110,0.3);
  border-left: 3px solid #7fff6e;
  border-radius: 14px;
  padding: 20px 24px;
  margin-bottom: 20px;
  font-size: 15px;
  line-height: 1.6;
  color: #111;
  box-shadow: 0 2px 12px rgba(0,0,0,0.04);
}

.summary-card .summary-label {
  font-family: var(--font-mono);
  font-size: 12px;
  color: #22a810;
  letter-spacing: 1.5px;
  text-transform: uppercase;
  margin-bottom: 8px;
}

/* DEFICIENCY CARDS */
.deficiency-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
  gap: 14px;
  margin-bottom: 20px;
}

.deficiency-card {
  background: #ffffff;
  border: 1px solid #e0e0ec;
  border-radius: 14px;
  padding: 20px;
  position: relative;
  overflow: hidden;
  transition: transform 0.2s, box-shadow 0.2s;
  box-shadow: 0 2px 10px rgba(0,0,0,0.05);
}

.deficiency-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 6px 20px rgba(0,0,0,0.08);
}

.deficiency-card::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 3px;
}

.deficiency-card.high::before   { background: var(--accent3); }
.deficiency-card.medium::before { background: #ffd166; }
.deficiency-card.low::before    { background: var(--accent); }

.deficiency-nutrient { font-size: 18px; font-weight: 800; margin-bottom: 6px; color: #111; }

.deficiency-status {
  font-family: var(--font-mono);
  font-size: 13px;
  color: var(--accent3);
  text-transform: uppercase;
  letter-spacing: 1px;
  margin-bottom: 14px;
}

.confidence-bar-wrap { margin-bottom: 14px; }

.confidence-label {
  display: flex;
  justify-content: space-between;
  font-family: var(--font-mono);
  font-size: 13px;
  color: var(--muted);
  margin-bottom: 6px;
}

.confidence-bar {
  height: 4px;
  background: #e8e8f0;
  border-radius: 2px;
  overflow: hidden;
}

.confidence-fill {
  height: 100%;
  background: var(--accent3);
  border-radius: 2px;
  transition: width 0.8s ease;
}

.evidence-list { font-family: var(--font-mono); font-size: 13px; color: var(--muted); line-height: 1.6; }

.evidence-list li {
  list-style: none;
  padding-left: 14px;
  position: relative;
  margin-bottom: 4px;
}

.evidence-list li::before { content: '›'; position: absolute; left: 0; color: #22a810; }

/* RAW TABLE */
.raw-section {
  background: #ffffff;
  border: 1px solid #e0e0ec;
  border-radius: 14px;
  overflow: hidden;
  margin-bottom: 20px;
  box-shadow: 0 2px 10px rgba(0,0,0,0.04);
}

.raw-section-header {
  padding: 16px 20px;
  border-bottom: 1px solid #e8e8f0;
  display: flex; align-items: center; justify-content: space-between;
  cursor: pointer;
  user-select: none;
  background: #f7f7fb;
}

.raw-section-header span {
  font-family: var(--font-mono);
  font-size: 14px;
  color: #555;
  letter-spacing: 1px;
  text-transform: uppercase;
}

.toggle-icon { transition: transform 0.2s; color: var(--muted); }
.toggle-icon.open { transform: rotate(180deg); }

.raw-table-wrap { display: none; padding: 16px 20px; }
.raw-table-wrap.open { display: block; }

table { width: 100%; border-collapse: collapse; font-family: var(--font-mono); font-size: 15px; }

th {
  text-align: left;
  color: var(--muted);
  font-size: 13px;
  letter-spacing: 1px;
  text-transform: uppercase;
  padding-bottom: 10px;
  border-bottom: 1px solid #e8e8f0;
}

td {
  padding: 10px 0;
  border-bottom: 1px solid #f0f0f8;
  color: #222;
}

tr:last-child td { border-bottom: none; }

.score-pill {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 500;
}

.score-high { background: rgba(255,107,107,0.12); color: #cc2222; }
.score-med  { background: rgba(255,209,102,0.18); color: #a07000; }
.score-low  { background: rgba(34,168,16,0.12);   color: #22a810; }

/* NO DEFICIENCY */
.no-deficiency {
  text-align: center;
  padding: 48px 24px;
  background: #ffffff;
  border: 1px solid #e0e0ec;
  border-radius: 16px;
  margin-bottom: 20px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.04);
}

.no-deficiency .icon { font-size: 48px; margin-bottom: 16px; }
.no-deficiency h3 { font-size: 20px; font-weight: 700; margin-bottom: 8px; color: #22a810; }
.no-deficiency p { color: var(--muted); font-size: 15px; }

/* ERROR */
.error-box {
  background: rgba(255,107,107,0.06);
  border: 1px solid rgba(255,107,107,0.25);
  border-radius: 12px;
  padding: 16px 20px;
  color: #cc2222;
  font-family: var(--font-mono);
  font-size: 15px;
  margin-bottom: 20px;
  display: none;
}

/* FOOTER */
footer {
  border-top: 1px solid #e0e0ec;
  padding: 24px 0;
  margin-top: 40px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-family: var(--font-mono);
  font-size: 13px;
  color: var(--muted);
}

/* ANIMATIONS */
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(16px); }
  to   { opacity: 1; transform: translateY(0); }
}

@media (max-width: 600px) {
  .hero h1 { font-size: 32px; }
  .deficiency-grid { grid-template-columns: 1fr; }
  footer { flex-direction: column; gap: 8px; text-align: center; }
}

.confidence-btn {
  display: inline-flex;
  align-items: center;
  padding: 6px 16px;
  background-color: #1D9E75;
  color: #ffffff;
  border-radius: 8px;
  font-size: 13px;
  font-weight: 600;
  text-decoration: none;
  transition: background 0.2s ease;
}

.confidence-btn:hover {
  background-color: #0F6E56;
}
```

---

### `frontend/dashboard.html`

Dietary Protocol Dashboard page — loaded after analysis via `window.location.href='dashboard.html'`. Reads `nutricheck_results` from `sessionStorage`.

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>NutriCheck — Dietary Protocol Dashboard</title>
  <meta name="description" content="Personalized dietary recovery protocol based on NutriCheck deficiency analysis"/>
  <link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap" rel="stylesheet"/>
  <link rel="stylesheet" href="dashboard.css"/>
</head>
<body>

<!-- TOP NAV -->
<nav class="top-nav" id="topNav">
  <a href="index.html" class="logo-text">Nutri<span>Check</span></a>
  <div class="nav-btns">
    <button onclick="scrollToSection('#severity-section')" class="nav-btn">🎯 Confidence Score</button>
    <button onclick="scrollToSection('#diet-section')" class="nav-btn nav-btn--primary">🥗 Dietary Plan</button>
  </div>
</nav>

<main class="container">
  <!-- HERO -->
  <section class="hero">
    <p class="hero-tag">PERSONALIZED PROTOCOL</p>
    <h1>Dietary <span class="hl">Recovery</span> Dashboard</h1>
    <p class="hero-sub">Evidence-based nutritional recovery plan generated from your clinical analysis.</p>
  </section>

  <!-- NO DATA BANNER -->
  <div id="noDataBanner" class="no-data" style="display:none;">
    <div class="no-data-icon">📋</div>
    <h3>No Analysis Data Found</h3>
    <p>Please analyze a report on the <a href="index.html">main page</a> first.</p>
  </div>

  <!-- SEVERITY & CONFIDENCE -->
  <section id="severity-section" class="section" style="display:none;">
    <h2 class="section-title">Severity Assessment & <span class="hl">Confidence</span></h2>
    <div id="severityCards" class="severity-grid"></div>
    <!-- Raw Scores -->
    <details class="raw-scores-details">
      <summary>View All Raw Model Scores</summary>
      <div id="rawScoresGrid" class="raw-grid"></div>
    </details>
  </section>

  <!-- DIETARY PLAN -->
  <section id="diet-section" class="section" style="display:none;">
    <div class="section-header-row">
      <h2 class="section-title">Dietary <span class="hl">Recovery</span> Plan</h2>
      <div class="toggle-wrap">
        <span class="toggle-label" id="toggleLabelVeg">🥬 Veg</span>
        <label class="toggle">
          <input type="checkbox" id="dietToggle" onchange="toggleDietMode()"/>
          <span class="toggle__slider"></span>
        </label>
        <span class="toggle-label" id="toggleLabelNv">🍗 Non-Veg</span>
      </div>
    </div>
    <div id="dietCards" class="diet-grid"></div>
  </section>

  <!-- EXERCISE -->
  <section id="exercise-section" class="section" style="display:none;">
    <h2 class="section-title">Exercise <span class="hl">Recommendations</span></h2>
    <p class="section-sub">Physical activities to complement your dietary recovery and enhance nutrient absorption.</p>
    <div id="exerciseCards" class="exercise-grid"></div>
  </section>

  <!-- ALL-CLEAR -->
  <section id="allClearSection" class="section" style="display:none;">
    <div class="all-clear-card">
      <div class="all-clear-icon">✅</div>
      <h2>No Deficiencies Detected</h2>
      <p id="allClearMsg">Your report shows no detected nutrient deficiencies. Maintain a balanced diet.</p>
      <a href="index.html" class="nav-btn nav-btn--primary" style="margin-top:20px;">← Back to Analyzer</a>
    </div>
  </section>
</main>

<!-- BOTTOM NAV -->
<footer class="bottom-nav" id="bottomNav">
  <button onclick="scrollToSection('#severity-section')" class="nav-btn">🎯 Confidence Score</button>
  <button onclick="scrollToSection('#diet-section')" class="nav-btn nav-btn--primary">🥗 Dietary Plan</button>
  <button onclick="scrollToSection('#exercise-section')" class="nav-btn">🏃 Exercises</button>
  <a href="index.html" class="nav-btn">← Back</a>
</footer>

<script src="dashboard.js"></script>
</body>
</html>
```

---

### `frontend/dashboard.js`

All dashboard logic: sessionStorage data loading, severity cards, dietary plan (veg/non-veg toggle), exercise recommendations.

**Key changes from original:**
- `renderConfExplanation()` removed entirely
- `init()` uses explicit `display = 'block'` and try-catch per render function
- `EXERCISE_DATA` expanded with Vitamin C, Vitamin K, Vitamin B entries
- `renderDiet()` is null-safe on toggle label elements
- Detection threshold lowered to 0.2 in backend config

> See `frontend/dashboard.js` for the full 289-line source.

---

### `frontend/dashboard.css`

Dashboard-specific stylesheet. Covers: top nav (glassmorphism sticky), severity cards with gauge bars, raw score chips, veg/non-veg toggle, diet cards, exercise cards, all-clear card, bottom nav, fade-up animations.

> See `frontend/dashboard.css` for the full 190-line source.

---

### `frontend/confidence..html`

> Dark-themed confidence analysis page with radial SVG gauges, ranked bar charts, and animated transitions. Uses `sessionStorage` to read prediction results from the main page.

**Key features:**
- Radial SVG half-circle gauges per deficiency (animated fill)
- Color-coded confidence levels: High (≥75% green), Medium (50-74% amber), Low (<50% red)
- All-clear banner when no deficiencies detected
- Full responsive design with staggered animations

> **Note:** Full source is 496 lines. See the file directly at `frontend/confidence..html` for the complete implementation.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/` | Root — returns API running status |
| `GET`  | `/health` | Health check — returns model loaded status |
| `POST` | `/predict` | Text input → NLP deficiency prediction |
| `POST` | `/predict/image` | Image upload → OCR → NLP prediction |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                    FRONTEND                          │
│  index.html ── app.js ── style.css                  │
│  confidence..html (dark-theme analysis page)        │
│                                                      │
│  Tab 1: Text Report Input                            │
│  Tab 2: Image Upload (OCR)                           │
│  Overlays: Confidence Gauges + Dietary Plan          │
└──────────────────┬──────────────────────────────────┘
                   │ REST API (fetch)
                   ▼
┌─────────────────────────────────────────────────────┐
│                   BACKEND (FastAPI)                   │
│                                                      │
│  routes/predict.py                                   │
│    ├── POST /predict        (text → NLP)             │
│    └── POST /predict/image  (image → OCR → NLP)     │
│                                                      │
│  services/ocr_service.py                             │
│    ├── Tesseract OCR (primary)                       │
│    ├── EasyOCR (handwriting fallback)                │
│    ├── Image preprocessing (deskew, CLAHE, sharpen)  │
│    ├── OCR correction regexes (medical terms)        │
│    ├── Garble detection (3-signal check)             │
│    └── Rule-based symptom extraction                 │
│                                                      │
│  services/nlp_service.py                             │
│    ├── BioBERT model (BertForSequenceClassification) │
│    ├── 7-class multi-label classification            │
│    │   (Iron, Calcium, Vit D, B12, B, C, K)         │
│    ├── Keyword boost (domain-specific)               │
│    └── Confidence normalization                      │
│                                                      │
│  services/report_parser.py                           │
│    ├── Text cleaning & normalization                 │
│    ├── Sentence splitting                            │
│    └── Nutrient mention extraction                   │
└──────────────────┬──────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────┐
│              MODEL (BioBERT fine-tuned)               │
│  model.safetensors  (~433MB)                         │
│  tokenizer.json     (~669KB)                         │
│  7 output labels for nutrient deficiency detection   │
└─────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | HTML5, Vanilla CSS, Vanilla JavaScript |
| **Backend** | Python 3.11+, FastAPI, Uvicorn |
| **ML Model** | BioBERT (dmis-lab/biobert-base-cased-v1.2), fine-tuned |
| **OCR** | Tesseract (primary), EasyOCR (fallback) |
| **Image Processing** | OpenCV, Pillow |
| **NLP** | HuggingFace Transformers, PyTorch |
| **Validation** | Pydantic v2 |

---

## Change Log

| Date | Change |
|------|--------|
| 2026-04-19 | Initial codebase documentation |
| 2026-04-20 | Lowered `CONFIDENCE_THRESHOLD` 0.3→0.2 for multi-deficiency detection |
| 2026-04-20 | Expanded `KEYWORD_BOOST` for Vitamin K (INR, clotting, bruising, ecchymosis…) and Vitamin C |
| 2026-04-20 | Added `dashboard.html`, `dashboard.js`, `dashboard.css` to frontend |
| 2026-04-20 | Removed `renderConfExplanation()` from dashboard |
| 2026-04-20 | Added exercise entries for Vitamin C, Vitamin K, Vitamin B in `EXERCISE_DATA` |
| 2026-04-20 | Fixed `renderDiet()` template literal bug (`.join` outside `${}`) |
| 2026-04-20 | `init()` now uses explicit `display=block` with try-catch per render |
| 2026-04-20 | Results page: multi-deficiency shows clean cards (no gauges); gauges only in Confidence overlay |

---

*Last updated: 2026-04-20*
