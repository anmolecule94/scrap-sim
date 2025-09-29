# src/inference_simulation.py

import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import time

# -------------------
# Paths and parameters
# -------------------
MODEL_PATH = "models/best_resnet18.pth"
DATA_FOLDER = "data/simulation-frames"  # folder with images for simulation
RESULT_CSV = "results/output.csv"
CONFIDENCE_THRESHOLD = 0.6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------
# Class names
# -------------------
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# -------------------
# Check model file
# -------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found at {MODEL_PATH}. "
        "Please run train_model.py first to generate a valid model."
    )

# -------------------
# Model setup
# -------------------
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
except (EOFError, RuntimeError) as e:
    raise RuntimeError(
        f"Failed to load model from {MODEL_PATH}. The file may be corrupted.\n"
        "Please delete the file and re-run train_model.py to regenerate it."
    ) from e

model = model.to(DEVICE)
model.eval()

# -------------------
# Image transform
# -------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -------------------
# Prepare results CSV
# -------------------
os.makedirs(os.path.dirname(RESULT_CSV), exist_ok=True)
results = []

# -------------------
# Simulation loop
# -------------------
image_files = sorted([f for f in os.listdir(DATA_FOLDER) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])

for img_name in image_files:
    img_path = os.path.join(DATA_FOLDER, img_name)
    image = Image.open(img_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, dim=1)
        predicted_class = CLASS_NAMES[pred_idx.item()]
        confidence = conf.item()

    flag = "⚠️ Low confidence" if confidence < CONFIDENCE_THRESHOLD else ""
    print(f"{img_name} -> {predicted_class} ({confidence:.2f}) {flag}")

    results.append({
        "image": img_name,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "flag": flag
    })

    # Simulate real-time frame capture
    time.sleep(0.5)

# Save results
df = pd.DataFrame(results)
df.to_csv(RESULT_CSV, index=False)
print(f"✅ Simulation complete. Results saved at {RESULT_CSV}")
