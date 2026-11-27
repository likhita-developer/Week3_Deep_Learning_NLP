import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "distilbert_emotion_model"

app = FastAPI(title="Emotion Prediction API")

# Load tokenizer and model only once when the API starts
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Emotion labels from the Emotion dataset
emotion_labels = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise"
}


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1)


@app.get("/")
def home():
    return {"message": "Emotion Prediction API is running"}


@app.post("/predict")
def predict(request: PredictionRequest):

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    confidence, predicted_class = torch.max(probabilities, dim=1)

    label_id = predicted_class.item()

    return {
        "text": request.text,
        "label": emotion_labels[label_id],
        "confidence": round(confidence.item(), 4)
    }