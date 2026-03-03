import os
import cv2
import pandas as pd
import json
from deepface import DeepFace
from tqdm import tqdm
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def analyze_utah_faces(input_dir, output_csv, output_json):
    """
    Scans the input directory for images and performs facial analysis using DeepFace.
    """
    supported_extensions = ('.jpg', '.jpeg', '.png')
    image_files = [
        os.path.join(input_dir, f) for f in os.listdir(input_dir)
        if f.lower().endswith(supported_extensions)
    ]
    
    if not image_files:
        logging.warning(f"No images found in {input_dir}")
        return

    results = []
    
    logging.info(f"Starting analysis on {len(image_files)} images...")
    
    for img_path in tqdm(image_files, desc="Analyzing Faces"):
        try:
            # Load image with OpenCV to bypass path encoding issues
            img = cv2.imread(img_path)
            if img is None:
                logging.warning(f"Could not read image: {img_path}")
                continue

            # 1. Attribute Analysis (Age, Gender, Race, Emotion)
            objs = DeepFace.analyze(
                img_path=img, 
                actions=['age', 'gender', 'race', 'emotion'],
                enforce_detection=False,
                detector_backend='retinaface'
            )
            
            # 2. Embedding Extraction (High precision 512-d)
            embedding_objs = DeepFace.represent(
                img_path=img, 
                model_name="Facenet512",
                enforce_detection=False,
                detector_backend='retinaface'
            )
            
            # Combine results
            for i, obj in enumerate(objs):
                # Flatten the result dictionary
                entry = {
                    "file_name": os.path.basename(img_path),
                    "face_id": i,
                    "age": obj['age'],
                    "dominant_gender": obj['dominant_gender'],
                    "dominant_race": obj['dominant_race'],
                    "dominant_emotion": obj['dominant_emotion'],
                    # Get embedding if available for this face
                    "embedding": embedding_objs[i]['embedding'] if i < len(embedding_objs) else None,
                    # Confidence/Region info
                    "face_confidence": obj.get('face_confidence', 0)
                }
                
                # Add specific race probabilities for finer analysis later
                for race, prob in obj['race'].items():
                    entry[f"race_{race}"] = prob
                
                results.append(entry)
                
        except Exception as e:
            logging.error(f"Error processing {img_path}: {e}")

    # Save to CSV (excluding embeddings for file size)
    if not results:
        logging.warning("No faces were successfully analyzed. No output files created.")
        return

    df = pd.DataFrame(results)
    
    if 'embedding' in df.columns:
        df_no_embeddings = df.drop(columns=['embedding'])
    else:
        df_no_embeddings = df
        
    df_no_embeddings.to_csv(output_csv, index=False)
    
    # Save full results to JSON (handle numpy types)
    def json_serializer(obj):
        import numpy as np
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        raise TypeError(f"Type {type(obj)} not serializable")

    with open(output_json, 'w') as f:
        json.dump(results, f, default=json_serializer)
        
    logging.info(f"Analysis complete. Results saved to {output_csv} and {output_json}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Analyze faces in a directory.")
    parser.add_argument("--input_dir", type=str, default="/Volumes/Seagate Portable Drive/Utahfaces/utah faces")
    parser.add_argument("--output_csv", type=str, default="/Volumes/Seagate Portable Drive/Utahfaces/analysis/results/face_analysis.csv")
    parser.add_argument("--output_json", type=str, default="/Volumes/Seagate Portable Drive/Utahfaces/analysis/results/face_analysis_full.json")
    
    args = parser.parse_args()
    
    analyze_utah_faces(args.input_dir, args.output_csv, args.output_json)
