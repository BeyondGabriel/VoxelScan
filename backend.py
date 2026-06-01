# backend.py
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
import torchvision.transforms as transforms
from PIL import Image
import io
import numpy as np
import os

app = FastAPI()

# Habilitar CORS (solo por si llamas desde otro origen, aunque ahora todo es local)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========== SERVIR ARCHIVOS ESTÁTICOS ==========
# Asumiendo que los archivos (index.html, etc.) están en la carpeta "static"
static_dir = os.path.join(os.path.dirname(__file__), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/", response_class=HTMLResponse)
async def get_index():
    """Servir el archivo index.html desde static/"""
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>index.html no encontrado en static/</h1>", status_code=404)

# ========== MODELO ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = os.path.join(os.path.dirname(__file__), "model_web.pt")
model = torch.jit.load(model_path, map_location=device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

CLASSES = ['COVID-19', 'Normal', 'Pneumonia-Bacterial', 'Pneumonia-Viral']

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Leer imagen
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert('RGB')
    
    # Preprocesar
    tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
    
    max_idx = np.argmax(probs)
    return {
        "clase": CLASSES[max_idx],
        "probabilidades": {cls: float(prob) for cls, prob in zip(CLASSES, probs)}
    }