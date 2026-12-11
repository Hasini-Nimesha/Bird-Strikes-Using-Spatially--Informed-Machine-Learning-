# Modeling the Spatial Epidemiology of Bird Strikes Using Spatially-Informed Machine Learning and Hotspot Detection Algorithms

Official repository for the paper:

> **Modeling the Spatial Epidemiology of Bird Strikes Using Spatially-Informed Machine Learning and Hotspot Detection Algorithms**
> Hasini Nimesha, Premanath Lakraj, Chanika Mannawaduge, Asanka Perera, Pubudu Sanjeewani*
> *Corresponding author: pubudu.sanjeewani@rmit.edu.au

![Status](https://img.shields.io/badge/status-under%20review-orange)
![Domain](https://img.shields.io/badge/domain-aviation%20safety-blue)
![Topic](https://img.shields.io/badge/topic-spatial%20ML-green)

---

## Overview

Bird strikes threaten aviation safety, yet severity-prediction models rarely account for spatial dependence. Most treat geolocation as a static covariate, or examine spatial structure only after model fitting.

This work develops a **spatially informed machine learning framework** that embeds spatial dependence directly into multiclass **damage-severity classification**. It combines:

1. **Spatial diagnostics**: Global Moran's I, Join Count test, Local Moran's I (LISA) and Getis-Ord G*ᵢ hotspot analysis.
2. **Spatial feature engineering**: spatial lag features and Moran eigenvector (spatial eigenvector filtering) features.
3. **Spatially informed classifiers**: including the proposed **Spatial Multinomial Random Forest (SMRF)**.
4. **Spatially blocked cross-validation** for hyperparameter tuning, to prevent spatial leakage.
5. **Risk mapping**: predicted severity surfaces, hotspot maps and seasonal risk windows.

## Key Findings

| Finding | Result |
|---|---|
| Global Moran's I | 0.317 (z = 4.12, p = 0.001) |
| Join Count test (BB) | z = 2.64, p = 0.0087 |
| SMRF test accuracy | **91.4%** |
| SMRF test F1-score | **0.902** |
| SMRF test GWROC (geographically weighted AUC) | **0.963** |
| F1 improvement over identical non-spatial RF | **+22.4 percentage points** |

- Severe bird strikes show **significant spatial clustering**.
- **Month, latitude and longitude** are the dominant predictors, followed by bird species and altitude, indicating strong seasonal-spatial interaction.
- Predicted risk surfaces identify **summer severity clusters** and short peak-risk windows in **August and September**.

### Model Comparison (Test Set)

| Model | Accuracy | F1 Score | GWROC |
|---|---|---|---|
| SLCM | 0.824 | 0.807 | 0.912 |
| SMLR | 0.847 | 0.822 | 0.930 |
| **SMRF** | **0.914** | **0.902** | **0.963** |
| GWNB | 0.826 | 0.812 | 0.915 |
| Spatial GAM | 0.843 | 0.818 | 0.927 |
| Bayesian Spatial Multinomial | 0.852 | 0.831 | 0.936 |

*SLCM: Spatial Latent Class Model; SMLR: Spatial Multinomial Logistic Regression; SMRF: Spatial Multinomial Random Forest; GWNB: Geographically Weighted Naive Bayes; GAM: Generalized Additive Model; GWROC: Geographically Weighted ROC.*

### Optimal SMRF Hyperparameters

| Hyperparameter | Value |
|---|---|
| `n_estimators` | 500 |
| `max_features` | `sqrt` |
| `max_depth` | 20 |
| `min_samples_split` | 5 |
| `min_samples_leaf` | 2 |

## Methodology

```
Input coordinates + feature vector
        │
        ▼
Assess spatial dependency (Moran's I, Join Count, LISA, Getis-Ord G*i)
        │
        ▼
Construct spatial weights matrix (contiguity / distance / KNN)
        │
        ▼
Generate spatial features (spatial lag, eigenvector filters)
        │
        ▼
Train classifier (SMRF and baselines) with spatially blocked CV
        │
        ▼
Evaluate: Accuracy, F1, GWROC + spatial diagnostics
        │
        ▼
Risk maps, hotspot maps, seasonal risk windows
```

The target variable is `DAMAGE_LEVEL`. Variables that define the target or are recorded as consequences of the incident (for example post-event damage descriptions and repair costs) are excluded from prospective prediction models to reduce target leakage.

## Dataset

The analysis uses a publicly available bird-strike dataset distributed through IEEE DataPort, derived from the FAA Wildlife Strike Database.

- **Source:** Rahaman, S. U., & Abdul, M. J. (2024). *Visualization of bird strike data in commercial aviation: A comprehensive overview* [Data set]. IEEE DataPort. https://doi.org/10.21227/v706-gp82
- **Coverage:** reported incidents from 2004 to 2024.
- **Geography:** approximately 95% of records are in the United States, so findings should be interpreted with this concentration in mind.

> The dataset is **not redistributed** in this repository. Please download it from IEEE DataPort and place it in the `data/` folder.

## Repository Structure

> Adjust this section to match the final layout of the repository.

```
.
├── data/                # Place the downloaded dataset here (not tracked)
├── notebooks/           # Exploratory analysis, spatial diagnostics, modelling
├── src/                 # Preprocessing, spatial features, models, evaluation
├── figures/             # Generated figures and maps
├── results/             # Metrics, tables, predictions
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.9+
- Typical geospatial and ML stack (adjust to match your code), for example: `numpy`, `pandas`, `scikit-learn`, `geopandas`, `libpysal`, `esda`, `matplotlib`, `seaborn`

### Installation

```bash
git clone https://github.com/Hasini-Nimesha/Bird-Strikes-Using-Spatially--Informed-Machine-Learning-.git
cd Bird-Strikes-Using-Spatially--Informed-Machine-Learning-
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Usage

1. Download the dataset from [IEEE DataPort](https://doi.org/10.21227/v706-gp82) and place it in `data/`.
2. Run the notebooks or scripts in order:
   1. Exploratory analysis and descriptive statistics
   2. Spatial autocorrelation and hotspot analysis (Moran's I, LISA, Getis-Ord G*ᵢ)
   3. Spatial feature construction (spatial lag, eigenvector filtering)
   4. Model training and spatial cross-validation
   5. Evaluation, feature importance and risk mapping

## Code Availability

The code, configurations and results will be released in this repository **upon acceptance** of the paper.

## Citation

If you use this work, please cite:

```bibtex
@article{nimesha_birdstrikes_spatial_ml,
  title   = {Modeling the Spatial Epidemiology of Bird Strikes Using Spatially-Informed Machine Learning and Hotspot Detection Algorithms},
  author  = {Nimesha, Hasini and Lakraj, Premanath and Mannawaduge, Chanika and Perera, Asanka and Sanjeewani, Pubudu},
  note    = {Manuscript under review}
}
```

Please also cite the dataset:

```bibtex
@misc{rahaman2024birdstrike,
  author    = {Rahaman, Shafeeq Ur and Abdul, Mahe Jabeen},
  title     = {Visualization of Bird Strike Data in Commercial Aviation: A Comprehensive Overview},
  year      = {2024},
  publisher = {IEEE DataPort},
  doi       = {10.21227/v706-gp82},
  url       = {https://doi.org/10.21227/v706-gp82}
}
```

## Authors and Affiliations

| Author | Affiliation |
|---|---|
| Hasini Nimesha | Faculty of Science, University of Technology Sydney, Australia |
| Premanath Lakraj | Department of Statistics, University of Colombo, Sri Lanka |
| Chanika Mannawaduge | School of Business, Law, Humanities and Pathways, University of Southern Queensland, Australia |
| Asanka Perera | School of Engineering & Digital Technologies, University of Southern Queensland, Australia |
| Pubudu Sanjeewani* | School of Computing Technologies, RMIT University, Australia |

\*Corresponding author: [pubudu.sanjeewani@rmit.edu.au](mailto:pubudu.sanjeewani@rmit.edu.au)

## AI Assistance Disclosure

The authors used ChatGPT (OpenAI) to assist with code development, data analysis and manuscript drafting, and reviewed and edited all content, taking full responsibility for the work.

## License

Add a license of your choice (for example MIT or Apache-2.0) and place the corresponding `LICENSE` file in the repository root.

## Contact

For questions or collaboration, please contact the corresponding author at [pubudu.sanjeewani@rmit.edu.au](mailto:pubudu.sanjeewani@rmit.edu.au) or open an issue in this repository.
