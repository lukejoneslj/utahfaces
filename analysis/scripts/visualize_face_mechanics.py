import cv2
import numpy as np
import matplotlib.pyplot as plt
from deepface import DeepFace
import os
import json

# Pew & Technical HUD Style Settings
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Inter', 'Arial', 'DejaVu Sans']

def create_face_mechanics_viz(img_path, output_path):
    """
    Creates a visual showing the face with landmark 'net' and its 512-d fingerprint.
    """
    # 1. Analyze and Capture Data
    try:
        # Get face and landmarks
        objs = DeepFace.analyze(img_path=img_path, actions=['age', 'gender', 'race', 'emotion'], detector_backend='retinaface')
        emb_obj = DeepFace.represent(img_path=img_path, model_name='Facenet512', detector_backend='retinaface')
        
        face_data = objs[0]
        embedding = np.array(emb_obj[0]['embedding'])
        region = face_data['region']
        landmarks = face_data.get('landmarks', {})
    except Exception as e:
        print(f"Error analyzing {img_path}: {e}")
        return

    # 2. Draw the "Technical" Face
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Create Overlay
    overlay = img_rgb.copy()
    
    # Draw Bounding Box (HUD style)
    x, y, w, h = region['x'], region['y'], region['w'], region['h']
    cv2.rectangle(overlay, (x, y), (x+w, y+h), (0, 255, 255), 2)
    # Corners
    len_c = 20
    cv2.line(overlay, (x, y), (x + len_c, y), (0, 255, 255), 5)
    cv2.line(overlay, (x, y), (x, y + len_c), (0, 255, 255), 5)
    
    # Draw Landmarks (The "Net")
    # RetinaFace gives 5 points. To make it a "net", we'll draw lines between them.
    pts = []
    if landmarks:
        for key, pt in landmarks.items():
            cv2.circle(overlay, (int(pt[0]), int(pt[1])), 4, (255, 0, 0), -1)
            pts.append((int(pt[0]), int(pt[1])))
        
        # Draw connections to simulate a net
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                cv2.line(overlay, pts[i], pts[j], (255, 0, 0), 1)

    # Blend original with overlay
    combined = cv2.addWeighted(img_rgb, 0.4, overlay, 0.6, 0)

    # 3. Create Multi-Panel Visualization
    fig = plt.figure(figsize=(15, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    
    # Pan 1: The Face with "Net"
    ax0 = fig.add_subplot(gs[:, 0:2])
    ax0.imshow(combined)
    ax0.set_title("ALGORITHM VIEW: Landmark Mesh & Tracking", loc='left', fontsize=14, fontweight='bold', color='#006699')
    ax0.axis('off')
    
    # Pan 2: The 512-D Fingerprint (Barcode)
    ax1 = fig.add_subplot(gs[0, 2])
    # Reshape to 16x32 for a rectangular grid look
    emb_grid = embedding.reshape(16, 32)
    ax1.imshow(emb_grid, cmap='viridis', aspect='auto')
    ax1.set_title("512-D VECTOR FINGERPRINT", fontsize=10, fontweight='bold')
    ax1.axis('off')
    
    # Pan 3: Measurements
    ax2 = fig.add_subplot(gs[1, 2])
    ax2.axis('off')
    stats_text = (
        f"DATA EXTRACTION:\n"
        f"-----------------\n"
        f"Age: ~{face_data['age']}\n"
        f"Gender: {face_data['dominant_gender']}\n"
        f"Race: {face_data['dominant_race'].title()}\n"
        f"Emotion: {face_data['dominant_emotion'].title()}\n\n"
        f"GEOMETRY:\n"
        f"Confidence: {face_data['face_confidence']:.2f}\n"
        f"Box: {w}x{h} px"
    )
    ax2.text(0, 1, stats_text, va='top', family='monospace', fontsize=14, color='#333333')
    ax2.set_title("BIOMETRIC MEASUREMENTS", fontsize=10, fontweight='bold')

    plt.suptitle(f"DeepFace Architecture: {os.path.basename(img_path)}", fontsize=20, fontweight='heavy', y=1.05)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Generated mechanics viz: {output_path}")

if __name__ == "__main__":
    BASE_DIR = "/Volumes/Seagate Portable Drive/Utahfaces"
    PUBLIC_DIR = os.path.join(BASE_DIR, "public_faces")
    OUTPUT_DIR = os.path.join(BASE_DIR, "analysis/results/charts")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Visualize first two public faces
    faces = sorted([f for f in os.listdir(PUBLIC_DIR) if f.endswith('.jpg')])[:2]
    for i, face in enumerate(faces):
        img_path = os.path.join(PUBLIC_DIR, face)
        output_path = os.path.join(OUTPUT_DIR, f"algorithm_mechanics_{i+1}.png")
        create_face_mechanics_viz(img_path, output_path)
