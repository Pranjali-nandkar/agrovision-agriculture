# AgroVision AI 🌱

AgroVision AI is an AI-powered agricultural decision-support system that brings crop recommendation, plant disease classification, soil-report processing, weather information, and evidence-grounded agricultural guidance into one workflow.

## Features

- **Crop Recommendation:** Predicts suitable crops from structured soil and environmental features.
- **Soil Report Processing:** Extracts relevant values from PDF soil reports using text parsing and OCR.
- **Plant Disease Classification:** Classifies leaf images using a YOLOv8 Nano classification model.
- **Weather Integration:** Retrieves supported environmental data through the Open-Meteo API.
- **Agricultural Assistant:** Combines semantic search, BM25 keyword retrieval, and Neo4j knowledge-graph retrieval, followed by reranking and evidence validation.

## Model Results

| Component | Reported result |
|---|---|
| Crop recommendation | 99.09% accuracy; 0.9910 macro F1-score |
| Plant disease classification | 75.40% Top-1 accuracy; 99.59% Top-5 accuracy |

*Results reflect the datasets and experimental setup described in the project report. The system is a decision-support prototype; predictions should be verified before being used for real-world agricultural decisions.*

## Screenshots

### 1. Dashboard
![AgroVision AI screenshot 1](Screenshots/1.png)

### 2. Crop Recommendation
![AgroVision AI screenshot 2](Screenshots/2.png)

### 3. Plant Disease Classification / Advisory
![AgroVision AI screenshot 3](Screenshots/3.png)

> Place the three repository screenshots in the `screenshots/` directory and name them exactly `1.png`, `2.png`, and `3.png`. If your screenshots show different modules, update the captions above.

## Technology Stack

- **Backend & data processing:** Python, Flask, Pandas, NumPy, scikit-learn
- **Machine learning & vision:** Random Forest, YOLOv8 Nano
- **Retrieval & knowledge base:** ChromaDB, BM25, Neo4j, cross-encoder reranking
- **Document processing:** PyMuPDF, EasyOCR
- **External data:** Open-Meteo API

## Project Team

- Pranjali Nandkar
- Ritika Varadkar
- Shreyas Kharat
- Sairaj Naikdhure

**Project Guide:** Dr. Santosh Tamboli  
**Department of Information Technology, Vidyalankar Institute of Technology**  
**Academic Year:** 2026–2027
