from functools import lru_cache
import joblib
from . import config

@lru_cache(maxsize=1)
def load_model():
    return joblib.load(config.MODELS_DIR / "complaint_classifier.joblib")

def classify(text):
    model = load_model()
    proba = model.predict_proba([text])[0]
    order = proba.argsort()[::-1]
    best = float(proba[order[0]])
    return {
        "category": str(model.classes_[order[0]]),
        "confidence": round(best, 3),
        "needs_review": best < config.CONFIDENCE_THRESHOLD,
        "top3": [{"category": str(model.classes_[i]), "confidence": round(float(proba[i]), 3)} for i in order[:3]],
    }
