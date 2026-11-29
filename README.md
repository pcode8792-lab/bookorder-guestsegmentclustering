# Hotel Booking & Guest Intelligence System

A modular Streamlit prototype for the Hotel Booking Demand dataset. It provides separate Booking and Guest segmentation workflows, manual preprocessing controls, feature engineering, four clustering algorithms, model comparison, cluster profiles and rule-based management recommendations.

## 1. Folder structure

```text
Hotel_Intelligence_System/
├── app.py
├── data/                         # Optional: place hotel_bookings.csv here
├── preprocessing/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   └── feature_selection.py
├── booking_segmentation/
│   ├── booking_clustering.py
│   ├── booking_tuning.py
│   └── booking_recommendations.py
├── guest_segmentation/
│   ├── guest_clustering.py
│   ├── guest_tuning.py
│   └── guest_recommendations.py
├── models/
│   ├── common.py
│   ├── kmeans_model.py
│   ├── kprototypes_model.py
│   ├── gmm_model.py
│   └── agglomerative_model.py
├── evaluation/
│   ├── clustering_metrics.py
│   ├── model_comparison.py
│   └── cluster_stability.py
├── results/
└── requirements.txt
```

## 2. Installation (Windows)

```bash
python -m venv venv
venv\Scripts\Activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Run

```bash
streamlit run app.py
```

Upload `hotel_bookings.csv` in the left sidebar. The app processes the uploaded file in memory; the CSV does not need to be copied into `data/`.

## 4. Workflow

1. Upload CSV.
2. Choose missing-value, duplicate and outlier handling in the sidebar.
3. Review Dashboard and Data Preprocessing.
4. Run Booking Segmentation and Guest Segmentation separately.
5. Select features, algorithms, cluster count and model parameters.
6. Review comparison metrics, cluster profiles and recommendations.
7. Download processed or clustered CSV results.

## 5. Algorithms and evaluation

- K-Means: `n_clusters`, `init`, `n_init`.
- K-Prototypes: mixed numerical/categorical input; `gamma` is exposed in the model helper.
- Gaussian Mixture Model: `n_components`, `covariance_type`.
- Agglomerative Clustering: `n_clusters`, `linkage`.
- Metrics: Silhouette (higher is better), Davies-Bouldin (lower is better), Calinski-Harabasz (higher is generally better).

For performance, the app fits models on a reproducible sample (default 6,000; adjustable up to 10,000) and applies models to the full dataset where the algorithm supports prediction. Agglomerative Clustering has no native `predict`; this prototype assigns remaining rows to the nearest fitted cluster centroid, which is an approximation and is disclosed in the UI.

## 6. Data and modelling cautions

- The `booking_value_estimate` feature is ADR multiplied by nights. It is an estimate, not actual collected revenue.
- `arrival_date_month` is encoded cyclically and by season; the original column is retained.
- `booking_changes` can be unavailable at initial booking creation. Exclude it if the analysis is intended to represent information available at booking creation.
- `reservation_status` and `reservation_status_date` are not used in the segmentation feature lists to reduce leakage risk.
- `agent` and `company` IDs are not treated as continuous quantities; presence indicators are engineered.
- The recommendation engine is transparent rule-based guidance, not a validated causal claim. Validate proposed actions with hotel business data.
- Country has high cardinality; one-hot encoding may create many dimensions. Consider grouping rare countries for larger experiments.
- Compare cluster quality, stability, cluster size and business interpretability; do not choose solely by one score.

## 7. Troubleshooting

If installation fails, use Python 3.10 or 3.11 in a fresh virtual environment. If `kmodes` fails to install, temporarily deselect K-Prototypes or install it with `pip install kmodes`.
