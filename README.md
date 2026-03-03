# Utah Faces Analysis

A data science project investigating facial similarity in Utah using `DeepFace`, `retinaface`, and `Facenet512`. This repository contains the full analysis pipeline, statistical significance tests, and high-precision visualizations.

## 📊 Key Findings (N=424)
- **Statistical Significance**: Utah faces in our sample show a higher average similarity score than the general population (LFW dataset), with a p-value < 0.05.
- **The "Utah Cluster"**: Utah faces tend to occupy a tighter shared facial geometry in latent space (t-SNE).
- **Biometric Hub**: Includes "Algorithm View" visualizations showing landmark alignment and 512-dimensional facial fingerprints.

## 📁 Repository Structure
- `analysis/scripts/`: Python scripts for face detection, attribute extraction, and visualization.
- `analysis/results/`: CSV/JSON data and Pew Research-style charts.
- `analysis/venv/`: (Excluded) Virtual environment.
- `utah faces/`: (Excluded) Raw screenshot dataset.
- `public_faces/`: (Excluded) LFW dataset sample.

## 🚀 Getting Started
1. Clone the repository.
2. Install dependencies: `pip install deepface pandas opencv-python seaborn scikit-learn scipy`.
3. Run `analysis/scripts/analyze_faces.py` to process images.
4. Run `analysis/scripts/compare_datasets.py` to generate statistical charts.

## 📺 YouTube Production
This data was generated for a YouTube video exploring "Do All Utahns Look the Same?". The visualizations are optimized for clear communication of complex biometric data.
