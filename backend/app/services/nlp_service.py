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
            raw_probs = torch.sigmoid(outputs.logits).cpu().numpy()[0]

        logger.info(f"Raw sigmoid probabilities: {raw_probs}")

        # ---------- KEYWORD BOOST ----------
        # Additive boost when relevant keywords are found in text
        # Multiple keyword matches per deficiency stack (up to 2x)
        text_lower = cleaned.lower()
        boosted_probs = raw_probs.copy()

        for idx, keywords in KEYWORD_BOOST.items():
            match_count = 0
            for kw in keywords:
                if kw in text_lower:
                    match_count += 1
                    if match_count >= 2:
                        break  # cap at 2 matches per deficiency
            if match_count > 0:
                boost_amount = 0.25 * match_count  # +0.25 per keyword match
                boosted_probs[idx] = min(1.0, boosted_probs[idx] + boost_amount)

        logger.info(f"After keyword boost: {boosted_probs}")

        # ---------- THRESHOLDING ON RAW PROBABILITIES ----------
        # Use the configured threshold on raw sigmoid values
        # This is the key fix: we decide deficiency vs no-deficiency
        # BEFORE any normalization, so that low-confidence outputs
        # correctly produce an empty (no deficiency) result.
        threshold = settings.CONFIDENCE_THRESHOLD  # default 0.3

        # All labels above threshold are reported (supports multiple deficiencies)
        pred_indices = np.where(boosted_probs >= threshold)[0]

        # DO NOT force top-N when nothing passes threshold.
        # If no label exceeds the threshold, the patient has
        # no detectable deficiency — that is a valid result.

        evidence_sentences = self.parser.split_into_sentences(cleaned)[:3]

        # ---------- BUILD RESULTS ----------
        # Normalize boosted_probs for display scores only
        display_probs = boosted_probs.copy()
        if display_probs.sum() > 0:
            display_probs = display_probs / display_probs.sum()

        results = []
        for idx in pred_indices:
            raw_val = float(boosted_probs[int(idx)])
            # Determine status based on raw sigmoid confidence
            if raw_val >= 0.6:
                status = "deficient"
            elif raw_val >= threshold:
                status = "borderline"
            else:
                status = "normal"
            results.append({
                "nutrient": DEFICIENCY_LABELS[int(idx)],
                "status": status,
                "confidence": round(raw_val, 4),
                "evidence": evidence_sentences,
            })

        # Sort results by confidence descending
        results.sort(key=lambda x: x["confidence"], reverse=True)

        raw_entities = sorted(
            [
                {
                    "nutrient": DEFICIENCY_LABELS[i],
                    "score": round(float(boosted_probs[i]), 4),
                }
                for i in range(len(DEFICIENCY_LABELS))
            ],
            key=lambda x: x["score"],
            reverse=True,
        )

        summary = self._build_summary(results, raw_entities)

        logger.info(f"Prediction result: {len(results)} deficiencies found")

        return {
            "deficiencies": results,
            "summary": summary,
            "raw_entities": raw_entities,
        }

    # ---------------- SUMMARY ----------------
    def _build_summary(self, results, raw_entities):

        if not results:
            max_score = raw_entities[0]["score"] if raw_entities else 0
            return (
                f"No nutritional deficiency detected. "
                f"All nutrient scores are below the detection threshold "
                f"(highest: {raw_entities[0]['nutrient']} at {max_score:.1%}). "
                f"The report appears normal."
            )

        nutrients = [r["nutrient"] for r in results]
        statuses = [r["status"] for r in results]

        if all(s == "borderline" for s in statuses):
            return f"Borderline levels detected for: {', '.join(nutrients)}. Consider monitoring."

        return f"Possible deficiencies detected: {', '.join(nutrients)}."


# ==================================================
# SINGLETON INSTANCE
# ==================================================
nlp_service = NLPService()
