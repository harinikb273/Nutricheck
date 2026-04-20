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