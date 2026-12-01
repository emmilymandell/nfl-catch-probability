## NFL Catch Probability & Receptions Over Expected (CPA) Model

An end-to-end machine learning and tracking analytics framework adapting expected-outcome modeling to NFL player-tracking data from the 2023 season.

### [View the Interactive Project Report Live Here](https://emmilymandell.github.io/nfl-catch-probability/)

## Project Overview

Traditional passing statistics, such as raw reception totals and completion percentage, fail to account for target difficulty at the moment of the throw. Modern sports analytics moves beyond binary completion statistics, by using spatial, temporal, and contextual features in detailed player-tracking data to predict the result of a play.

This project develops:

1.  **Catch Probability Model**: Estimates the likelihood that a targeted receiver completes a pass given spatial coordinates, movement dynamics, and route context at pass release ($t_{\text{release}}$).

2.  **Catch Probability Added (CPA / ROE)**: Measures net catch execution above or below model expectation on every targeted pass attempt.

3.  **Model Diagnostics & Explainability**: Evaluates out-of-sample probability calibration, ROC-AUC discrimination, and feature directionality via SHAP (*SHapley Additive exPlanations*).

## Methodology & Pipeline

### 1. Data Processing & Feature Engineering

- **Dataset**: NFL tracking data (10 Hz pre-pass and post-pass frames) from the 2023 NFL season alongside play-level annotations.
- **Temporal Alignment**: Isolates targeted receivers with complete pre-pass and post-pass tracking records and extracts exact release ($t_{\text{release}}$) and arrival ($t_{\text{arrival}}$) frames to prevent post-throw leakage.
- **Release-Frame & Contextual Features**:
  - `distance_to_ball`: Euclidean distance (yards) from receiver position at release to the ball landing spot.
  - `min_def_separation`: Minimum Euclidean distance (yards) to the nearest defensive coverage player at release.
  - `speed_at_release`: Instantaneous receiver speed ($\text{yd/s}$) at throw release.
  - `flight_time`: Ball-in-flight duration (`arrival_frame - release_frame`).
  - `receiver_alignment` & `route_of_targeted_receiver`: Categorical pre-snap alignment and route concept indicators.

### 2. Catch Probability Model (`XGBoost`)

- **Model Choice**: Gradient Boosted Decision Tree classifier (`binary:logistic`, evaluated via `logloss`) with 5-Fold Group Cross-Validation partitioned by `game_id` and early stopping (`early_stopping_rounds = 20`).
- **Feature Vector**: 
$$\text{Features } X = (\text{distance\_to\_ball}, \text{min\_def\_separation}, \text{speed\_at\_release}, \text{flight\_time}, \text{receiver\_alignment}, \text{route})$$
- **Predicted Catch Probability**: 
$$\widehat{P}(\text{Catch}_i) = P(\text{Caught}_i = 1 \mid X_i)$$

### 3. Catch Probability Added (CPA / Receptions Over Expected)

For each targeted pass $i$, using out-of-fold cross-validation predictions: $$\text{CPA}_i = \text{Caught}_i - \widehat{P}(\text{Catch}_i)$$ - **Outcomes**: - Completed Pass: $\text{Caught}_i = 1$ - Incomplete Pass: $\text{Caught}_i = 0$

### 4. Diagnostics & SHAP Interpretability

- **Calibration & Discrimination**: Compares binned out-of-fold predicted probabilities against empirical completion rates and evaluates classification separation via ROC-AUC.
- **SHAP Analysis**: Computes per-observation SHAP values using `SHAPforxgboost` (`shap.values()`, `shap.prep()`, and `shap.plot.summary()`) to quantify how feature values shift catch log-odds up or down.

## Tech Stack & Analytical Ecosystem

- **Language**: R (v4.3+) & Quarto (`.qmd`)
- **Primary Libraries**:
  - `tidyverse` (Tracking data ingestion, spatial feature engineering, and route/player CPA aggregation)
  - `xgboost` (Gradient boosted classification, game-grouped 5-fold cross-validation, and out-of-fold prediction)
  - `pROC` (ROC curve construction and AUC calculation)
  - `SHAPforxgboost` (SHAP value computation and beeswarm summary visualizations)
  - `ggplot2` & `knitr` (Play trajectory visualizations, calibration/ROC plots, and formatted markdown tables)

## How to Reproduce this Analysis

To clone this repository and reproduce the statistical summaries locally:

1.  Clone the repository: \`\`\`bash git clone [https://github.com/emmilymandell/nfl-catch-probability.git](https://github.com/emmilymandell/nfl-catch-probability.git)
