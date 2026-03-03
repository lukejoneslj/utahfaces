import os
import shutil
from sklearn.datasets import fetch_lfw_people
import matplotlib.pyplot as plt

def prepare_public_dataset(output_dir, n_samples=123):
    """
    Fetches the LFW dataset and saves a sample of images to disk for analysis.
    """
    print(f"Fetching LFW dataset (sampling {n_samples} faces)...")
    lfw = fetch_lfw_people(min_faces_per_person=1, resize=None)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save a random subset of images
    import numpy as np
    np.random.seed(42)
    indices = np.random.choice(len(lfw.images), n_samples, replace=False)
    
    for i, idx in enumerate(indices):
        img = lfw.images[idx]
        img_path = os.path.join(output_dir, f"public_face_{i:03d}.jpg")
        # Support for different intensity ranges
        if img.max() <= 1.0:
            plt.imsave(img_path, img, cmap='gray' if len(img.shape) == 2 else None)
        else:
            plt.imsave(img_path, img.astype('uint8'), cmap='gray' if len(img.shape) == 2 else None)
            
    print(f"Saved {n_samples} public faces to {output_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare public faces dataset.")
    parser.add_argument("--n_samples", type=int, default=212)
    args = parser.parse_args()
    
    BASE_DIR = "/Volumes/Seagate Portable Drive/Utahfaces"
    PUBLIC_DIR = os.path.join(BASE_DIR, "public_faces")
    prepare_public_dataset(PUBLIC_DIR, n_samples=args.n_samples)
