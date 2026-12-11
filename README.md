# Bird Strikes Using Spatially Informed Machine Learning Models

Bird strikes threaten aviation safety, yet severity-prediction mod-
els rarely account for spatial dependence, treating geolocation as a
static covariate or examining spatial structure only after model fit-
ting. This study develops a spatially informed machine learning frame-
work that embeds spatial dependence directly into multiclass damage-
severity classification.Using records from a publicly available bird-
strike database in commercial aviation, global Moran’s I (0.317; z =
4.12; p = 0.001) and a join count test (z = 2.64; p = 0.0087) con-
firmed significant clustering of severe strikes, while Local Moran’s
I and Getis-Ord G* delineated statistically significant hotspots and
coldspots. Spatial lag and eigenvector features were integrated into
a random forest classifier, and hyperparameters were tuned using spa-
tially blocked cross-validation to prevent spatial leakage. The resulting
Spatial Multinomial Random Forest (SMRF) achieved a test accuracy
of 91.4%, an F1-score of 0.902 and a geographically weighted AUC of
0.963, improving the F1-score by 22.4 percentage points over an other-
wise identical non-spatial random forest. Month, latitude and longitude
were the dominant predictors, followed by bird species and altitude,
indicating strong seasonal–spatial interaction. Predicted risk surfaces
identified summer severity clusters and short peak-risk windows in Au-
gust and September. The framework offers airport authorities a trans-
ferable, location-aware tool for targeted, seasonally adaptive wildlife
hazard management.
