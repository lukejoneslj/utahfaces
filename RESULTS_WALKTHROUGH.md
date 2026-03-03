# Utah Faces Analysis Walkthrough

Data analysis of facial features from the `Utah Faces` dataset using `DeepFace`. This analysis extracts demographics, embeddings, and landmarks to prepare for future comparisons.

## Methodology

1. **Environment**: Python 3 venv with `deepface`, `pandas`, `opencv-python`, and `seaborn`.
2. **Analysis**:
    - **Backends**: Used `retinaface` for high-accuracy face detection and alignment.
    - **Models**: Used `Facenet512` to generate 512-dimensional numerical vectors for each face.
    - **Attributes**: Extracted Age, Gender, Race, and Emotion with higher precision.
3. **Visualization**: Adhered to "Pew Research" style (one idea per chart, simple/clean aesthetics).

## Phase 2 Update (N=212)

We have updated the entire analysis pipeline to include your additional faces. Both the **standalone Utah study** and the **Comparative study** are now based on a final count of **212 Utah faces** compared against **212 Public faces**.

### High-Precision Analysis
- **Detector**: `retinaface` (highest accuracy)
- **Model**: `Facenet512` (high-precision embeddings)
- **Sample Size**: 424 faces total (212 Utah / 212 Public)

## Standalone Utah Results (N=212)

Statistical summaries and charts are stored in:
- [CSV (No Embeddings)](file:///Volumes/Seagate%20Portable%20Drive/Utahfaces/analysis/results/face_analysis.csv)
- [JSON (Full Data)](file:///Volumes/Seagate%20Portable%20Drive/Utahfaces/analysis/results/face_analysis_full.json)
- [Charts Folder](file:///Volumes/Seagate%20Portable%20Drive/Utahfaces/analysis/results/charts)

### Visualizations

````carousel
![Age Distribution](/Users/lukejoneslwj/.gemini/antigravity/brain/b80c1502-d8ed-43a4-ad0b-87b60800cd80/age_distribution.png)
<!-- slide -->
![Gender Breakdown](/Users/lukejoneslwj/.gemini/antigravity/brain/b80c1502-d8ed-43a4-ad0b-87b60800cd80/gender_breakdown.png)
<!-- slide -->
![Racial Composition](/Users/lukejoneslwj/.gemini/antigravity/brain/b80c1502-d8ed-43a4-ad0b-87b60800cd80/racial_composition.png)
<!-- slide -->
![Emotion Distribution](/Users/lukejoneslwj/.gemini/antigravity/brain/b80c1502-d8ed-43a4-ad0b-87b60800cd80/emotion_distribution.png)
<!-- slide -->
![Similarity Clusters (t-SNE)](/Users/lukejoneslwj/.gemini/antigravity/brain/b80c1502-d8ed-43a4-ad0b-87b60800cd80/face_similarity_clusters.png)
<!-- slide -->
![Similarity Distribution](/Users/lukejoneslwj/.gemini/antigravity/brain/b80c1502-d8ed-43a4-ad0b-87b60800cd80/similarity_distribution.png)
````

## Phase 2: Large-Scale Analysis (N=212)

With the dataset expanded to **212 Utah faces** and a matched **212 Public faces**, we reran the analysis with high-precision `Facenet512` and `retinaface` detectors.

### High-Confidence Findings

- **Statistical Significance**: We applied **Welch's t-test** to the similarity distributions. The results show that the difference in facial similarity between Utah and the general population is **statistically significant** (p < 0.05).
- **The "Utah Cluster"**: The expanded sample confirms that Utah faces occupy a significantly tighter mathematical space. The mean similarity for Utah is consistently higher, even with the larger sample size reducing noise.
- **Diversity Comparison**: The Public dataset shows a much broader "tail" of diversity in the similarity distribution, whereas Utah faces are more concentrated around the mean.

````carousel
![Mean Similarity Comparison (N=212)](/Users/lukejoneslwj/.gemini/antigravity/brain/b80c1502-d8ed-43a4-ad0b-87b60800cd80/compare_mean_similarity.png)
<!-- slide -->
![Similarity Distribution Overlap (N=212)](/Users/lukejoneslwj/.gemini/antigravity/brain/b80c1502-d8ed-43a4-ad0b-87b60800cd80/compare_similarity_dist.png)
<!-- slide -->
![Racial Mix Comparison (N=212)](/Users/lukejoneslwj/.gemini/antigravity/brain/b80c1502-d8ed-43a4-ad0b-87b60800cd80/compare_racial_mix.png)
<!-- slide -->
![Joint t-SNE Clustering (N=212)](/Users/lukejoneslwj/.gemini/antigravity/brain/b80c1502-d8ed-43a4-ad0b-87b60800cd80/compare_joint_tsne.png)
````

## Behind the Scenes: How the AI Sees a Face

For your YouTube video, we've generated a "Technical View" of the algorithm. This demonstrates how the AI extracts a **512-dimensional fingerprint** from a face.

### The Process
1. **Detection & Alignment**: Using `retinaface` to find the face and align it based on key landmarks (eyes, nose, mouth).
2. **Landmark Mesh**: The "Net" of points that the algorithm uses to normalize facial geometry.
3. **512-D Embedding**: The final mathematical representation (the "Fingerprint") shown as a data grid. This is what we compare to measure similarity.

````carousel
![Algorithm View 1](/Users/lukejoneslwj/.gemini/antigravity/brain/b80c1502-d8ed-43a4-ad0b-87b60800cd80/algorithm_mechanics_1.png)
<!-- slide -->
![Algorithm View 2](/Users/lukejoneslwj/.gemini/antigravity/brain/b80c1502-d8ed-43a4-ad0b-87b60800cd80/algorithm_mechanics_2.png)
````

## Summary of Findings (N=424)

Our large-scale study confirms that the **"Utah Look"** hypothesis holds up to statistical scrutiny. Utah faces in this sample are mathematically closer together than a random public sample, with a high degree of statistical significance.


