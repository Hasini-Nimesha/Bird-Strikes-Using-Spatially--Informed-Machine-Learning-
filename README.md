# Spatially-Informed Machine Learning for Bird Strike Severity Classification and Hotspot Detection

This repository contains the code used for modeling the spatial epidemiology of bird strikes using FAA-derived bird-strike records. The study integrates spatial autocorrelation diagnostics, hotspot detection, and spatially informed machine learning for multiclass damage-severity classification, including the proposed **Spatial Multinomial Random Forest (SMRF)**.

## Framework

![Framework](figures/BirdStrikesMethodology.png)

## Overview

Bird strikes threaten aviation safety, yet severity-prediction models rarely account for spatial dependence. Most treat geolocation as a static covariate, or examine spatial structure only after model fitting. This limits their ability to identify high-risk zones at useful granularity.

This work develops a **spatially informed machine learning framework** that embeds spatial dependence directly into multiclass damage-severity classification. Spatial lag and spatial eigenvector features are integrated into a random forest classifier, and hyperparameters are tuned with spatially blocked cross-validation to prevent spatial leakage. The fitted model is then used to generate geospatial risk maps and to identify seasonal peak-risk windows.

### Main Contributions

1. A novel geospatial-machine learning framework that incorporates spatial dependence into conventional classification pipelines for context-aware bird strike risk assessment.
2. Operationalization of spatial information (spatial lag and Moran eigenvector features) as an active component of the predictive process rather than background data.
3. Improved severity classification: SMRF improves the F1-score by **22.4 percentage points** over an otherwise identical non-spatial random forest.
4. Spatial risk mapping and statistically significant hotspot/coldspot detection (Local Moran's I and Getis-Ord G*ᵢ).
5. Identification of seasonal-spatial interactions and short peak-risk windows to support proactive, location-aware wildlife hazard management.

## Method

The framework combines spatial statistics with machine learning in four stages:

1. **Spatial dependence diagnostics:**
   - Global Moran's I (Monte Carlo permutation test, 999 resamples) and the Join Count test for global clustering.
   - Local Moran's I (LISA) with multiple-testing correction, and the Getis-Ord G*ᵢ statistic (inverse distance weighting) for local hotspots and coldspots.
2. **Spatial weights:** contiguity-based (Queen/Rook) or distance-threshold neighborhoods, row-standardized.
3. **Spatial feature engineering:**
   - **Spatial lag** of predictors, `x̃_i = Σ_j w_ij x_j`, appended to the original feature vector.
   - **Spatial eigenvector filtering (SEF):** Moran eigenvectors from the doubly centered weights matrix `C = MWM`, keeping eigenvectors with positive spatial autocorrelation.
4. **Spatially informed classification:** multinomial classifiers trained on the spatially augmented features `x*_i`. The paper also formulates an optional spatially regularized loss, `L_total = L_CE + λ Σ_ij w_ij Σ_k (p̂_ik − p̂_jk)²`, which penalizes abrupt spatial changes in predicted class probabilities.

Models compared: Spatial Latent Class Model (SLCM), Spatial Multinomial Logistic Regression (SMLR), **SMRF**, Geographically Weighted Naive Bayes (GWNB), Spatial GAM, and Bayesian Spatial Multinomial.

## Dataset

- **Source:** publicly available bird-strike dataset in commercial aviation distributed through IEEE DataPort, derived from the FAA Wildlife Strike Database.
  - Rahaman, S. U., & Abdul, M. J. (2024). *Visualization of bird strike data in commercial aviation: A comprehensive overview* [Data set]. IEEE DataPort. https://doi.org/10.21227/v706-gp82
- **Coverage:** reported incidents between 2004 and 2024. Approximately 95% of records are in the United States, which should be considered when interpreting spatial patterns and generalizability.
- **Target variable:** `DAMAGE_LEVEL` (recorded damage-severity category).
- **Predictors:** geographic (latitude, longitude), temporal (month, time of day), environmental (e.g., sky condition, precipitation), species, and operational variables (e.g., strike height, speed, distance from airport, damaged component).
- **Leakage control:** variables that define the target or are recorded as consequences of the incident (post-event damage descriptions and repair-cost information) are excluded from prospective prediction models.

> The dataset is not redistributed in this repository. Please download it from IEEE DataPort and place it in the `data/` folder.

## Experimental Setup

- Spatial dependence is assessed first (Moran's I, Join Count, LISA, Getis-Ord G*ᵢ) to justify including spatial features.
- Models are trained on spatially augmented features and evaluated on a held-out test set using **Accuracy**, **F1-score**, and **GWROC** (geographically weighted ROC/AUC).
- Hyperparameters are tuned by **grid search with spatially blocked cross-validation**, which preserves the geographic structure of the data and reduces spatial leakage.
- Non-parametric tests (Shapiro-Wilk and Levene's tests for assumption checking, then Kruskal-Wallis) are used for exploratory comparison of height, speed, and distance across damage levels.

### Optimal SMRF Hyperparameters

| Hyperparameter | Value |
|---|---|
| `n_estimators` | 500 |
| `max_features` | `sqrt` |
| `max_depth` | 20 |
| `min_samples_split` | 5 |
| `min_samples_leaf` | 2 |

## Results

### Spatial Autocorrelation

| Statistic | Value | Z-Score | p-Value | Interpretation |
|---|---:|---:|---:|---|
| Global Moran's I | 0.317 | 4.12 | 0.001 | Significant positive spatial autocorrelation |
| Join Count Test (BB) | 0.342 | 2.64 | 0.0087 | Clustering of high-severity strikes |

### Classification Performance

| Model | Set | Accuracy | F1 Score | GWROC |
|---|---|---:|---:|---:|
| SLCM | Train | 0.835 | 0.820 | 0.918 |
| SLCM | Test | 0.824 | 0.807 | 0.912 |
| SMLR | Train | 0.860 | 0.841 | 0.938 |
| SMLR | Test | 0.847 | 0.822 | 0.930 |
| **SMRF** | Train | **0.921** | **0.909** | **0.967** |
| **SMRF** | Test | **0.914** | **0.902** | **0.963** |
| GWNB | Train | 0.838 | 0.825 | 0.922 |
| GWNB | Test | 0.826 | 0.812 | 0.915 |
| Spatial GAM | Train | 0.855 | 0.837 | 0.935 |
| Spatial GAM | Test | 0.843 | 0.818 | 0.927 |
| Bayesian Spatial Multinomial | Train | 0.865 | 0.847 | 0.943 |
| Bayesian Spatial Multinomial | Test | 0.852 | 0.831 | 0.936 |

SMRF achieves a test accuracy of **91.4%**, an F1-score of **0.902** and a GWROC of **0.963**, and improves the F1-score by 22.4 percentage points over an otherwise identical non-spatial random forest.

### Significant Hotspots (Getis-Ord G*ᵢ)

| Location | Z-Score | p-Value | Class | Dominant Species | Period |
|---|---:|---:|---|---|---|
| JFK, New York | 3.21 | 0.001 | Hotspot | Mourning Dove | Jun-Aug |
| PHX, Arizona | 2.95 | 0.003 | Hotspot | American Kestrel | Mar-May |
| LAX, California | 2.88 | 0.004 | Hotspot | Killdeer | Aug-Sep |
| ATL, Georgia | 2.76 | 0.006 | Hotspot | Rock Pigeon | May-Jul |
| BOS, Massachusetts | 2.68 | 0.007 | Hotspot | Gulls | Jul-Sep |
| SEA, Washington | -2.25 | 0.024 | Coldspot | Canada Goose | Nov-Jan |

The full hotspot table (including DAL, ORD and DEN) is in the paper.

### Exploratory Inference

Kruskal-Wallis tests showed significant differences across damage levels for all three continuous variables: HEIGHT (H = 2234.30), SPEED (H = 148.04) and DISTANCE (H = 12253.59), all with p < 0.001.

## Interpretability

- **Feature importance:** month, latitude and longitude were the dominant predictors, followed by bird species and altitude, indicating a strong seasonal-spatial interaction. Time of day and damaged engine also ranked among the influential features.
- **Seasonal risk windows:** peak activity occurred in **August and September**, with high-risk windows of Aug 6-10 and Sep 6-10, and additional elevated activity during Oct 18-22 and Nov 18-22.
- **Predicted risk surfaces:** summer severity clusters were identified, and predicted severity clusters overlapped with FAA high-density air traffic zones.

## Repository Structure

> Adjust this section to match the final layout of the repository.

```
.
├── data/               # Place the downloaded dataset here (not tracked)
├── figures/            # Framework figure and generated maps
├── notebooks/          # EDA, spatial diagnostics, modelling
├── src/                # Preprocessing, spatial features, models, evaluation
├── README.md           # Project outline
└── requirements.txt    # Libraries
```

## Code Availability

The code, configurations and results will be released in this repository upon acceptance of the associated paper.

## Get Started

1. Clone the GitHub repo

```bash
git clone https://github.com/Hasini-Nimesha/Bird-Strikes-Using-Spatially--Informed-Machine-Learning-.git
cd Bird-Strikes-Using-Spatially--Informed-Machine-Learning-
```

2. Set up the environment

```bash
pip install -r requirements.txt
```

3. Check out [dataset](#dataset) and [experimental-setup](#experimental-setup) for dataset preparation and how experiments are run.

## Limitations

- The dataset is derived from the FAA reporting system, so about 95% of records are in the United States. Spatial patterns and generalizability to other regions should be interpreted with this in mind.
- The analysis relies on reported incidents, so reporting practices may influence observed spatial patterns, and low-density areas may partly reflect under-reporting.
- Predicted risk surfaces and seasonal windows describe statistical associations in historical data and are not causal explanations of avian behavior.

Future work will extend the framework to additional regions and data sources, and incorporate richer dynamic environmental inputs such as weather and radar data.

## Citation

```bibtex
@article{nimesha2026birdstrikes,
  title  = {Modeling the Spatial Epidemiology of Bird Strikes Using Spatially-Informed Machine Learning and Hotspot Detection Algorithms},
  author = {Nimesha, Hasini and Lakraj, Premanath and Mannawaduge, Chanika and Perera, Asanka and Sanjeewani, Pubudu},
  year   = {2026},
  note   = {Manuscript under review}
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

## Acknowledgments

Data used in this study were obtained from the publicly available bird-strike dataset distributed through IEEE DataPort, derived from the FAA Wildlife Strike Database. The authors used ChatGPT (OpenAI) to assist with code development, data analysis and manuscript drafting, and reviewed and edited all content, taking full responsibility for the work.

## Contact

For questions about the code or the paper, please contact:

- **Hasini Nimesha**: hasini.n.subasingha@student.uts.edu.au (Faculty of Science, University of Technology Sydney, Sydney, Australia)
- **Pubudu Sanjeewani** (corresponding author): pubudu.sanjeewani@rmit.edu.au (School of Computing Technologies, RMIT University, Melbourne, Victoria 3000, Australia)
