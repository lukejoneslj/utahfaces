import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
import os

# Pew Style Settings
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Inter', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.edgecolor'] = '#333333'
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

def load_data(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    embeddings = [e['embedding'] for e in data if e.get('embedding') is not None]
    df = pd.DataFrame(data)
    return np.array(embeddings), df

def compare_utah_vs_public(utah_json, public_json, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    X_utah, df_utah = load_data(utah_json)
    X_public, df_public = load_data(public_json)
    
    # --- CHART 1: Mean Similarity Comparison with Significance ---
    print("Calculating similarities and significance...")
    sim_utah = cosine_similarity(X_utah)[np.triu_indices(len(X_utah), k=1)]
    sim_public = cosine_similarity(X_public)[np.triu_indices(len(X_public), k=1)]
    
    from scipy.stats import ttest_ind
    t_stat, p_val = ttest_ind(sim_utah, sim_public, equal_var=False)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    means = [np.mean(sim_utah), np.mean(sim_public)]
    labels = ['Utah Faces\n(N=212)', 'Public Dataset\n(N=212)']
    bars = ax.bar(labels, means, color=[PEW_COLORS[1], PEW_COLORS[0]], width=0.6)
    ax.set_ylabel("Average Cosine Similarity Score", fontsize=12)
    ax.grid(axis='y')
    
    # Add data labels and p-value
    for i, v in enumerate(means):
        ax.text(i, v + 0.005, f"{v:.3f}", ha='center', fontweight='bold', fontsize=14)
    
    significance = "Significant" if p_val < 0.05 else "Not Significant"
    ax.text(0.95, 0.95, f"p-value: {p_val:.4e}\n({significance})", 
            transform=ax.transAxes, ha='right', va='top', fontsize=12, 
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='#CCCCCC'))
    
    save_pew_style_plot(fig, "Statistical Comparison of Facial Similarity", "compare_mean_similarity.png", output_dir)

    # --- CHART 2: Overlapping Distribution ---
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.kdeplot(sim_utah, color=PEW_COLORS[1], fill=True, label='Utah Faces', ax=ax)
    sns.kdeplot(sim_public, color=PEW_COLORS[0], fill=True, label='Public Dataset', ax=ax)
    ax.set_xlabel("Similarity Score", fontsize=12)
    ax.set_ylabel("Density of Pairs", fontsize=12)
    ax.legend(frameon=False)
    save_pew_style_plot(fig, "Facial Similarity Distribution: Utah vs. Public", "compare_similarity_dist.png", output_dir)

    # --- CHART 3: Racial Mix Comparison ---
    fig, ax = plt.subplots(figsize=(12, 6))
    utah_race = df_utah['dominant_race'].value_counts(normalize=True).rename('Utah')
    public_race = df_public['dominant_race'].value_counts(normalize=True).rename('Public')
    combined_race = pd.concat([utah_race, public_race], axis=1).fillna(0)
    combined_race.plot(kind='bar', color=[PEW_COLORS[1], PEW_COLORS[0]], ax=ax)
    ax.set_ylabel("Percentage of Sample", fontsize=12)
    ax.set_yticklabels(['{:,.0%}'.format(x) for x in ax.get_yticks()])
    ax.legend(frameon=False)
    save_pew_style_plot(fig, "Racial Composition Comparison", "compare_racial_mix.png", output_dir)

    # --- CHART 4: Joint t-SNE Clustering ---
    print("Computing Joint t-SNE...")
    X_combined = np.vstack([X_utah, X_public])
    groups = ['Utah'] * len(X_utah) + ['Public'] * len(X_public)
    
    n_samples = X_combined.shape[0]
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    X_2d = tsne.fit_transform(X_combined)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    for group, color in zip(['Public', 'Utah'], [PEW_COLORS[0], PEW_COLORS[1]]):
        mask = [g == group for g in groups]
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1], label=group, alpha=0.6, color=color, s=40, edgecolors='w', linewidth=0.3)
    
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, title="Dataset Origin")
    save_pew_style_plot(fig, "Face Space Analysis: Do Utahns Cluster Separately?", "compare_joint_tsne.png", output_dir)

if __name__ == "__main__":
    BASE_DIR = "/Volumes/Seagate Portable Drive/Utahfaces"
    UTAH_JSON = os.path.join(BASE_DIR, "analysis/results/face_analysis_full.json")
    PUBLIC_JSON = os.path.join(BASE_DIR, "analysis/results/public_face_analysis_full.json")
    OUTPUT_DIR = os.path.join(BASE_DIR, "analysis/results/charts")
    
    compare_utah_vs_public(UTAH_JSON, PUBLIC_JSON, OUTPUT_DIR)
