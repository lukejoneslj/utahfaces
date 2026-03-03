import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
import os

# Set Pew Research Style Aesthetics
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Inter', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.labelcolor'] = '#333333'
plt.rcParams['xtick.color'] = '#333333'
plt.rcParams['ytick.color'] = '#333333'
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'

PEW_COLORS = ['#006699', '#CC3333', '#FFCC33', '#6699CC', '#99CCFF', '#CCCCCC']

def save_pew_style_plot(fig, title, filename, output_dir):
    plt.title(title, loc='left', pad=20, fontsize=16, fontweight='bold', color='#222222')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.patch.set_facecolor('white')
    output_path = os.path.join(output_dir, filename)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")

def generate_similarity_visualizations(json_path, output_dir):
    if not os.path.exists(json_path):
        print(f"Error: {json_path} not found.")
        return
        
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    embeddings = []
    labels = []
    for entry in data:
        if 'embedding' in entry and entry['embedding'] is not None:
            embeddings.append(entry['embedding'])
            labels.append(entry.get('dominant_gender', 'Unknown'))
            
    if not embeddings:
        print("No embeddings found for visualization.")
        return
        
    X = np.array(embeddings)
    os.makedirs(output_dir, exist_ok=True)

    # --- CHART 1: t-SNE Clustering (Face Similarity Clusters) ---
    print("Computing t-SNE projection...")
    # Adjust perplexity if dataset is small
    n_samples = X.shape[0]
    perp = min(30, n_samples - 1)
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, init='pca', learning_rate='auto')
    X_embedded = tsne.fit_transform(X)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    # Color by gender or another attribute to see if there are patterns
    unique_labels = list(set(labels))
    colors = sns.color_palette("husl", len(unique_labels))
    
    for i, label in enumerate(unique_labels):
        mask = [l == label for l in labels]
        ax.scatter(X_embedded[mask, 0], X_embedded[mask, 1], 
                   label=label, alpha=0.7, color=colors[i], s=50, edgecolors='w', linewidth=0.5)
    
    ax.legend(title="Dominant Gender", frameon=False, loc='upper right')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Similarity Dimension 1", fontsize=12)
    ax.set_ylabel("Similarity Dimension 2", fontsize=12)
    save_pew_style_plot(fig, "Clustering of Facial Similarity (t-SNE)", "face_similarity_clusters.png", output_dir)

    # --- CHART 2: Cosine Similarity Distribution ---
    print("Computing pairwise similarities...")
    sim_matrix = cosine_similarity(X)
    # Extract upper triangle without diagonal to get unique pairs
    indices = np.triu_indices_from(sim_matrix, k=1)
    similarities = sim_matrix[indices]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(similarities, bins=30, color=PEW_COLORS[0], kde=True, ax=ax)
    ax.set_xlabel("Cosine Similarity Score (0 to 1)", fontsize=12)
    ax.set_ylabel("Frequency of Pairs", fontsize=12)
    ax.grid(axis='y')
    ax.axvline(np.mean(similarities), color=PEW_COLORS[1], linestyle='--', label=f'Mean Similarity: {np.mean(similarities):.3f}')
    ax.legend(frameon=False)
    save_pew_style_plot(fig, "How Similar is the Utah Faces Dataset?", "similarity_distribution.png", output_dir)

if __name__ == "__main__":
    BASE_DIR = "/Volumes/Seagate Portable Drive/Utahfaces"
    JSON_PATH = os.path.join(BASE_DIR, "analysis/results/face_analysis_full.json")
    OUTPUT_DIR = os.path.join(BASE_DIR, "analysis/results/charts")
    
    generate_similarity_visualizations(JSON_PATH, OUTPUT_DIR)
