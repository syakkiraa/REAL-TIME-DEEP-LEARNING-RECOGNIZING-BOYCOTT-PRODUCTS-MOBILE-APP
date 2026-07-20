from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image
import io

# -------------------------
# APP SETUP
# -------------------------
app = FastAPI(title="Real-Time Deep Learning Mobile App for Recognizing Boycotted Products API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # OK for dev / FYP
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# LOAD MODEL
# -------------------------
model = YOLO("best.pt")

# -------------------------
# BRAND DATABASE (BDS INFO PRESERVED)
# -------------------------
BRAND_DB = {
    0: {"brand": "100PLUS", "category": "nonboycott", "background": "No boycott record for this brand."},
    1: {"brand": "Adabi", "category": "nonboycott", "background": "No boycott record for this brand."},
    2: {"brand": "Buldak", "category": "nonboycott", "background": "No boycott record for this brand."},
    3: {"brand": "Dutchlady", "category": "nonboycott", "background": "No boycott record for this brand."},
    4: {"brand": "HL", "category": "nonboycott", "background": "No boycott record for this brand."},
    5: {"brand": "Hupseng", "category": "nonboycott", "background": "No boycott record for this brand."},
    6: {"brand": "Marina", "category": "nonboycott", "background": "No boycott record for this brand."},
    7: {"brand": "Milo", "category": "boycott", "background": "Milo is a product of Nestlé, a multinational food and beverage company. It appears on several boycott lists (especially in Pakistan and activist sites) that include Nestlé products among those to avoid due to alleged links or investments in Israel.  Website Source: Milo is included in boycott lists banning Nestlé and related products."},
    8: {"brand": "Misedaap", "category": "nonboycott", "background": "No boycott record for this brand."},
    9: {"brand": "Nutella", "category": "boycott", "background": "Nutella is a chocolate-hazelnut spread made by Ferrero. It appears on boycott lists because Ferrero’s Asia headquarters is listed in Holon, Israel — and some boycott guides interpret that as a reason to avoid the product.  Website Source: Nutella listed among brands to avoid on Boykot Market and The Witness boycott guides."},
    10: {"brand": "Skittles", "category": "boycott", "background": "Skittles is a candy brand under Mars, Incorporated. It appears on some boycott lists compiled by activists and independent lists that group Mars products with companies alleged to have ties to Israel.  Website Source: Skittles is included in broad boycott lists that list many Mars products as brands to boycott."},
    11: {"brand": "Snickers", "category": "boycott", "background": "Snickers is made by Mars, Incorporated. It shows up on boycott sites because Mars was reported to enter into investments and projects in Israel (e.g., a food-tech partnership with Jerusalem Venture Partners), which some boycott directories cite.  Website Source: Snickers is specifically listed as boycotted on Boykot Market with the claimed reason noted."},
    12: {"brand": "TicTac", "category": "boycott", "background": "Tic Tac is a mint and candy brand from Ferrero. It is sometimes grouped in general boycott lists because Ferrero as a parent company appears on some boycott lists due to its presence or operations linked to Israel.  Website Source: Tic Tac and Ferrero brands appear in broader boycott lists compiled by activist sources."},
    13: {"brand": "Vsoy", "category": "nonboycott", "background": "No boycott record for this brand."},
    14: {"brand": "Ayambrand", "category": "nonboycott", "background": "No boycott record for this brand."},
    15: {"brand": "Gardenia", "category": "nonboycott", "background": "No boycott record for this brand."},
    16: {"brand": "Shinramyun", "category": "nonboycott", "background": "No boycott record for this brandt."},
    17: {"brand": "Spritzer", "category": "nonboycott", "background": "No boycott record for this brand."},
    18: {"brand": "Yakult", "category": "nonboycott", "background": "No boycott record for this brand."},
    19: {"brand": "Yeos", "category": "nonboycott", "background": "No boycott record for this brand."},
    20: {"brand": "Zus", "category": "nonboycott", "background": "No boycott record for this brand."},
}

# -------------------------
# HEALTH CHECK (CRITICAL)
# -------------------------
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "FastAPI backend is running"
    }

# -------------------------
# HOME (OPTIONAL)
# -------------------------
@app.get("/")
def home():
    return {"message": "API running"}

# -------------------------
# PREDICT (LOGO DETECTION)
# -------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()

    # Ensure image is RGB and correct size
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((640, 640))

    # Run YOLO prediction
    results = model.predict(image, conf=0.25, imgsz=640)[0]

    detected_brands = []

    if results.boxes is not None and len(results.boxes) > 0:
        for box in results.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            if class_id in BRAND_DB:
                brand_info = BRAND_DB[class_id]

                detected_brands.append({
                    "class_id": class_id,
                    "brand": brand_info["brand"],
                    "category": brand_info["category"],   # boycott / nonboycott
                    "background": brand_info["background"],  # BDS reason
                    "confidence": round(confidence * 100, 2)
                })

    return {
        "success": True,
        "detected_count": len(detected_brands),
        "detected_brands": detected_brands
    }
