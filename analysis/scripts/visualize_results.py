import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set Pew Research Style Aesthetics
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Inter', 'Arial', 'DejaVu Sans'] # Standard, clean fonts
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.labelcolor'] = '#333333'
plt.rcParams['xtick.color'] = '#333333'
plt.rcParams['ytick.color'] = '#333333'
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'

# Pew-inspired Color Palette
PEW_COLORS = ['#006699', '#CC3333', '#FFCC33', '#6699CC', '#99CCFF', '#CCCCCC']

def save_pew_style_plot(fig, title, filename, output_dir):
    """
    Applies final Pew-style formatting and saves the plot.
    """
    plt.title(title, loc='left', pad=20, fontsize=16, fontweight='bold', color='#222222')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Add a thin gray line at the top to mimic report style
    fig.patch.set_facecolor('white')
    
    output_path = os.path.join(output_dir, filename)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")

def generate_visualizations(csv_path, output_dir):
    """
    Generates individual charts, each communicating exactly one idea.
    """
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Run the analysis script first.")
        return
        
    df = pd.read_csv(csv_path)
    os.makedirs(output_dir, exist_ok=True)

    # --- CHART 1: Age Distribution ---
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(df['age'], bins=15, color=PEW_COLORS[0], kde=True, ax=ax)
    ax.set_xlabel("Estimated Age (Years)", fontsize=12)
    ax.set_ylabel("Number of Individuals", fontsize=12)
    ax.grid(axis='y')
    save_pew_style_plot(fig, "Age Distribution of Utah Faces Dataset", "age_distribution.png", output_dir)

    # --- CHART 2: Dominant Gender Breakdown ---
    fig, ax = plt.subplots(figsize=(10, 6))
    gender_counts = df['dominant_gender'].value_counts()
    gender_counts.plot(kind='bar', color=[PEW_COLORS[3], PEW_COLORS[1]], ax=ax)
    ax.set_xlabel("Predicted Gender", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.grid(axis='y')
    save_pew_style_plot(fig, "Gender Breakdown in Sample", "gender_breakdown.png", output_dir)

    # --- CHART 3: Racial Composition (Dominant) ---
    fig, ax = plt.subplots(figsize=(10, 6))
    race_counts = df['dominant_race'].value_counts()
    race_counts.plot(kind='barh', color=PEW_COLORS[0], ax=ax)
    ax.set_xlabel("Count", fontsize=12)
    ax.set_ylabel("Predicted Race", fontsize=12)
    ax.grid(axis='x')
    save_pew_style_plot(fig, "Dominant Racial Attributes in Utah Faces", "racial_composition.png", output_dir)
    
    # --- CHART 4: Emotional State ---
    fig, ax = plt.subplots(figsize=(10, 6))
    emotion_counts = df['dominant_emotion'].value_counts()
    emotion_counts.plot(kind='pie', autopct='%1.1f%%', colors=sns.color_palette("pastel"), ax=ax)
    ax.set_ylabel("") # Hide label
    save_pew_style_plot(fig, "Distribution of Dominant Facial Expressions", "emotion_distribution.png", output_dir)

if __name__ == "__main__":
    BASE_DIR = "/Volumes/Seagate Portable Drive/Utahfaces"
    CSV_PATH = os.path.join(BASE_DIR, "analysis/results/face_analysis.csv")
    OUTPUT_DIR = os.path.join(BASE_DIR, "analysis/results/charts")
    
    generate_visualizations(CSV_PATH, OUTPUT_DIR)
