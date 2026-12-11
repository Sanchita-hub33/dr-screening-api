from fastapi import FastAPI, File, UploadFile
from PIL import Image
import io
import os
import urllib.request
import torch
import torch.nn as nn
from torchvision import models, transforms

app = FastAPI()

MODEL_PATH = "best_resnet50_v3.pth"
MODEL_URL = "https://huggingface.co/SanchitaDeb/dr-resnet50-model/resolve/main/best_resnet50_v3.pth?download=true"

if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

device = torch.device("cpu")
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, 5)
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

CLASSES = [
    "No Diabetic Retinopathy",
    "Mild Diabetic Retinopathy",
    "Moderate Diabetic Retinopathy",
    "Severe Diabetic Retinopathy",
    "Proliferative Diabetic Retinopathy"
]

@app.get("/")
def home():
    return {"status": "DR Screening API is running 24/7"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        pred_idx = torch.argmax(probs).item()
        confidence = round(probs[pred_idx].item() * 100, 2)

    return {
        "dr_detected": pred_idx > 0,
        "severity": CLASSES[pred_idx],
        "confidence": f"{confidence}%"
    }
