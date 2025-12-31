# Autonomous Road Audit & Pothole Detection System

An end-to-end AI solution for road maintenance that detects potholes in real-time, tracks unique instances to avoid double-counting, and logs GPS coordinates for automated infrastructure auditing.



## 🚀 Key Features
- **Real-Time Detection:** Powered by a custom-trained YOLOv8 model.
- **Model Optimization:** Includes TFLite (FP16/FP32) and ONNX formats for high-speed CPU performance (30+ FPS).
- **Unique Pothole Tracking:** Uses Centroid Tracking and Temporal Stability (5-frame confirmation) to ensure each pothole is counted only once.
- **GPS & Speed Simulation:** Integrated dashboard showing live speed (KM/H) and Latitude/Longitude coordinates.
- **Automated Reporting:** Generates a `road_audit_report.csv` log and an interactive `road_audit_map.html` with GPS markers.

## 📁 Project Structure
```text
/Pothole-Detection-System
├── /models          # Optimized brains (TFLite, SavedModel, .pt)
├── /src             # Main Application & Training logic
├── /docs            # Training results (F1-Curve, PR-Curve, Results.png)
├── /assets          # UI Icons and project images
├── requirements.txt # Python dependencies
└── README.md        # Project documentation