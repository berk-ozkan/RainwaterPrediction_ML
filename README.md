# Rainwater Harvesting Prediction with Machine Learning

Predicts **daily rainfall** from weather-station measurements, to estimate how much rainwater a site could collect. I built it to support decisions in my family's mechanical installation business: for example, checking before a new factory project whether rainwater storage would be worthwhile.

## Data
860 days of daily observations (2021–2023) from the Menemen weather station, İzmir, Turkey. The dataset itself is not shared for privacy reasons.

| Input | Description |
|---|---|
| `BB` | Daily vapour pressure |
| `GMS` | Daily minimum temperature |
| `GOAB` | Daily average actual pressure |
| `GONN` | Daily average relative humidity |
| **`GTY`** (target) | Daily total precipitation |

## Method
1. Remove missing rows, standardise the inputs, split 90 % training / 10 % test.
2. Train four scikit-learn regressors with tuned hyper-parameters: k-Nearest Neighbours (k = 7), Decision Tree (max depth 4), Random Forest (max depth 3) and Support Vector Regression (polynomial kernel, degree 5).
3. Compare them on the test set with Mean Absolute Error (MAE) and R².

## Results (test set)

| Model | MAE | R² |
|---|---|---|
| **Decision Tree** | 1.14 | **0.82** |
| k-Nearest Neighbours | 1.06 | 0.81 |
| Random Forest | 1.49 | 0.66 |
| Support Vector Regression | 1.56 | 0.43 |

The decision tree explained the most variance; k-NN had the lowest average error. Full write-up: [project report (PDF)](https://berk-ozkan.github.io/portfolio/assets/documents/Berk-Ozkan-PredictionRainwaterMLAlgorithm-Documentation.pdf).

## Run it
```bash
pip install pandas scikit-learn
python Pred_Rainwater_w_ML.py
```
Set the path to your own `Dataset.csv` (with the columns above) in the script before running.

## Acknowledgement
Developed in 2023 during a programming course with Asst. Prof. Onur Uğurlu, who gave academic advice on the project.
