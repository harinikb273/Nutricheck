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
