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

# Mapping from OCR rule-based labels to model nutrient names
RULE_TO_NUTRIENT = {
    "Iron_Def":     "Iron",
    "Calcium_Def":  "Calcium",
    "Vit_D_Def":    "Vitamin D",
    "Vit_B12_Def":  "Vitamin B12",
    "Vit_C_Def":    "Vitamin C",
    "Vit_K_Def":    "Vitamin K",
}

def get_final_predictions(extracted_text: str, model_deficiencies: list) -> list:
    """
    Merges BioBERT model output with rule-based detections from OCR.
    Rule-based wins when symptom keywords are clearly present in text.

    model_deficiencies is a list of dicts:
      [{"nutrient": "Iron", "status": "deficient", "confidence": 0.85, "evidence": [...]}]
    """
    rule_detected = []

    # Parse the tag injected by ocr_service
    if '[RULE_DETECTED:' in extracted_text:
        match = re.search(r'\[RULE_DETECTED:(.+?)\]', extracted_text)
        if match:
            rule_detected = [r.strip() for r in match.group(1).split(',')]

    if not rule_detected:
        return model_deficiencies

    # Get nutrients already in model results
    existing_nutrients = {d["nutrient"] for d in model_deficiencies}

    for rule_label in rule_detected:
        nutrient_name = RULE_TO_NUTRIENT.get(rule_label, rule_label)

        if nutrient_name in existing_nutrients:
            # Boost existing entry to full confidence
            for d in model_deficiencies:
                if d["nutrient"] == nutrient_name:
                    d["confidence"] = 1.0
                    d["status"] = "deficient"
                    logger.info(f"Rule override → {nutrient_name} boosted to 1.0")
                    break
        else:
            # Add new deficiency from rule-based detection
            model_deficiencies.append({
                "nutrient": nutrient_name,
                "status": "deficient",
                "confidence": 1.0,
                "evidence": ["Detected via symptom keyword matching in OCR text"],
            })
            logger.info(f"Rule added → {nutrient_name} = DEFICIENT (from OCR)")

    return model_deficiencies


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
    # Pass original extracted_text (with tag) + model's deficiency list
    merged_deficiencies = get_final_predictions(
        extracted_text,          # contains [RULE_DETECTED:...] tag
        result["deficiencies"]   # BioBERT model output list
    )

    # Rebuild summary to reflect merged results
    if merged_deficiencies:
        nutrients = [d["nutrient"] for d in merged_deficiencies]
        summary = f"Possible deficiencies detected: {', '.join(nutrients)}."
    else:
        summary = result["summary"]

    return PredictionResponse(
        patient_id=patient_id,
        deficiencies=merged_deficiencies,
        summary=summary,
        raw_entities=result["raw_entities"],
    )