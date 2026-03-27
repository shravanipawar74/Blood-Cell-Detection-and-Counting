from flask import Flask, render_template, request, jsonify, send_file
from ultralytics import YOLO
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

app = Flask(__name__)

# --------------------- Model ----------------------
# use the model produced by training (train2)
MODEL_PATH = "runs/detect/train2/weights/best.pt"
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Please train or supply weights.")
model = YOLO(MODEL_PATH)

CLASS_NAMES = {
    0: "Platelets",
    1: "RBC",
    2: "WBC"
}

COLORS = {
    "Platelets" : (0, 165, 255),    # orange (BGR format)
    "RBC" : (0, 0, 255),            # red (BGR format)
    "WBC" : (255, 0, 0)             # blue (BGR format)
}

# ---------------------- Paths -----------------------
OUTPUT_DIR = "static/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PROCESSED_IMAGE = os.path.join(OUTPUT_DIR, "processed.jpg")
CHART_IMAGE = os.path.join(OUTPUT_DIR, "chart.png")
PDF_REPORT = os.path.join(OUTPUT_DIR, "blood_report.pdf")

# ----------------------- Global Storage ----------------
latest_counts = {}
latest_boxes = {}
latest_health_report = {}

# -------------------- Routes --------------------------
@app.route("/")
def index():
    return render_template("index.html")

# ----------------- Health Analysis Function -------------------------
def analyze_blood_health(rbc, wbc, platelets):
    """
    Analyzes blood cell counts and provides health insights.
    Returns a dictionary with status messages, health score, and risk level.
    """
    health_report = {
        "rbc_status": "",
        "rbc_level": "normal",
        "wbc_status": "",
        "wbc_level": "normal",
        "platelet_status": "",
        "platelet_level": "normal",
        "health_score": 100,
        "risk_level": "Low Risk"
    }
    
    # RBC Analysis
    if rbc < 50:
        health_report["rbc_status"] = "Low RBC – Possible Anemia"
        health_report["rbc_level"] = "critical"
        health_report["health_score"] -= 30
    elif rbc > 200:
        health_report["rbc_status"] = "High RBC – Possible Polycythemia"
        health_report["rbc_level"] = "warning"
        health_report["health_score"] -= 15
    else:
        health_report["rbc_status"] = "RBC Normal"
    
    # WBC Analysis
    if wbc > 300:
        health_report["wbc_status"] = "Very High WBC – Leukemia Risk"
        health_report["wbc_level"] = "critical"
        health_report["health_score"] -= 30
    elif wbc > 150:
        health_report["wbc_status"] = "High WBC – Possible Infection"
        health_report["wbc_level"] = "warning"
        health_report["health_score"] -= 15
    else:
        health_report["wbc_status"] = "WBC Normal"
    
    # Platelet Analysis
    if platelets < 100:
        health_report["platelet_status"] = "Low Platelets – Dengue / Bleeding Risk"
        health_report["platelet_level"] = "critical"
        health_report["health_score"] -= 30
    elif platelets > 400:
        health_report["platelet_status"] = "High Platelets – Clotting Risk"
        health_report["platelet_level"] = "warning"
        health_report["health_score"] -= 15
    else:
        health_report["platelet_status"] = "Platelets Normal"
    
    # Determine Risk Level
    if health_report["health_score"] > 80:
        health_report["risk_level"] = "Low Risk"
    elif health_report["health_score"] >= 50:
        health_report["risk_level"] = "Moderate Risk"
    else:
        health_report["risk_level"] = "High Risk"
    
    return health_report

# ----------------- Prediction -------------------------
@app.route("/predict", methods=["POST"])
def predict():
    global latest_counts, latest_boxes

    file = request.files["image"]
    img_bytes = file.read()
    nping = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nping, cv2.IMREAD_COLOR)

    print(f"[DEBUG] Image shape: {img.shape}")
    
    results = model(img)[0]
    
    print(f"[DEBUG] Model detected {len(results.boxes)} boxes")
    print(f"[DEBUG] Confidence threshold may filter low-confidence detections")

    counts = {name: 0 for name in CLASS_NAMES.values()}
    boxes_data = []

    h, w = img.shape[ :2]

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = CLASS_NAMES[cls_id]
        
        print(f"[DEBUG] Box: {class_name} conf={conf:.3f}")

        counts[class_name] += 1

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = COLORS[class_name]

        # Draw only rectangle (no text labels)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Save for frontend canvas
        boxes_data.append({
            "x": x1,
            "y": y1,
            "w": x2 - x1,
            "h": y2 - y1,
            "label": class_name,
            "confidence": round(conf * 100, 1),
            "color": f"rgb{color}"
        })

    cv2.imwrite(PROCESSED_IMAGE, img)

    latest_counts = counts
    latest_boxes = boxes_data
    
    print(f"[DEBUG] Final counts: {counts}")

    # make path web‑friendly (forward slashes) and add timestamp to prevent caching
    img_path = PROCESSED_IMAGE.replace('\\', '/')
    return jsonify({
        "counts": counts,
        "boxes": boxes_data,
        "image": img_path
    })

# -------------------- CHART ---------------------
def generate_chart(counts):
    plt.figure(figsize=(4, 3))
    plt.bar(counts.keys(), counts.values())
    plt.title("Blood Cell Distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(CHART_IMAGE)
    plt.close()

# ------------------ PDF ------------------
def generate_pdf():
    doc = SimpleDocTemplate(PDF_REPORT, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("<b>AI Hematology Analysis Report</b>", styles["Title"]))
    story.append(Spacer(1, 12))

    date_str = datetime.now().strftime("%d %b %Y | %H:%M")
    story.append(Paragraph(f"Generated on: {date_str}", styles["Normal"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Processed Blood Smear Image</b>", styles["Heading2"]))
    story.append(RLImage(PROCESSED_IMAGE, width=400, height=250))
    story.append(Spacer(1, 14))

    table_data = [["Cell Type", "Count"]]
    for k, v in latest_counts.items():
        table_data.append([k, str(v)])

    story.append(Paragraph("<b>Detection Summary</b>", styles["Heading2"]))
    story.append(Table(table_data))
    story.append(Spacer(1, 14))

    story.append(Paragraph("<b>Cell Distribution Chart</b>", styles["Heading2"]))
    story.append(RLImage(CHART_IMAGE, width=300, height=200))
    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "This report is generated using an AI-based system and is intended "
        "for research and educational purposes only.",
        styles["Normal"]
    ))

    doc.build(story)

# ------------------------ Download --------------------
@app.route("/download-report")
def download_report():
    if not latest_counts:
        return "No report available. Please analyze an image first."
    
    generate_chart(latest_counts)
    generate_pdf()
    return send_file(PDF_REPORT, as_attachment=True)

# --------------------- Main ---------------------------
if __name__ == "__main__":
    app.run(debug=True)
    