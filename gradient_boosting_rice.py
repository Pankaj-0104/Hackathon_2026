"""Reproduce the Tamil Nadu Gradient Boosting rice-yield experiment.

Dependencies: Python 3.12, numpy, pandas, scikit-learn.
Install: python -m pip install numpy pandas scikit-learn
Run: python gradient_boosting_rice.py

Input: Tamil_Nadu_Rice_Model_Dataset.csv, in the same folder as this script.
No other input files or downloads are required.
Results are exploratory: the 2024 test year was examined in earlier experiments.
The within-10% metric is tolerance accuracy, not classification accuracy.
"""
import argparse
import json
from pathlib importt Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline

FEATURES = ['spi', 'dry_spell_fraction', 'ndvi_vci', 'lswi_deviation']
CONFIGS = [
    ('Squared error, depth 1', {'loss': 'squared_error', 'max_depth': 1}),
    ('Huber, depth 1', {'loss': 'huber', 'max_depth': 1}),
    ('Squared error, depth 2', {'loss': 'squared_error', 'max_depth': 2}),
]

def build_model(config):
    # Imputation is fitted only on training rows. Tree models need no scaling.
    return make_pipeline(
        SimpleImputer(strategy='median'),
        GradientBoostingRegressor(
            n_estimators=80, learning_rate=0.03, min_samples_leaf=8,
            random_state=42, **config
        ),
    )

def predict_yield(model, frame):
    departure_pct = model.predict(frame[FEATURES])
    return np.maximum(0, frame['baseline_yield_kg_ha'].to_numpy()
                      * (1 + departure_pct / 100))

def evaluate(actual, predicted):
    relative_error = np.abs(predicted - actual) / actual
    return {
        'mae_kg_ha': float(mean_absolute_error(actual, predicted)),
        'rmse_kg_ha': float(np.sqrt(mean_squared_error(actual, predicted))),
        'r_squared': float(r2_score(actual, predicted)),
        'mape_percent': float(relative_error.mean() * 100),
        'within_10_percent_count': int((relative_error <= 0.10).sum()),
        'within_10_percent_accuracy': float((relative_error <= 0.10).mean() * 100),
        'district_count': len(actual),
    }

def main(data_path, output_dir):
    df = pd.read_csv(data_path)
    required = FEATURES + ['district', 'year', 'baseline_yield_kg_ha',
                           'yield_kg_ha', 'yield_change_pct']
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if df.duplicated(['district', 'year']).any():
        raise ValueError('Expected one observation per district and year.')
    if df[['yield_kg_ha', 'baseline_yield_kg_ha', 'yield_change_pct']].isna().any().any():
        raise ValueError('Missing outcomes or historical baselines.')
    if (df[['yield_kg_ha', 'baseline_yield_kg_ha']] <= 0).any().any():
        raise ValueError('Yield and historical baseline must be positive.')

    # Year is the agricultural year's start: 2022 means 2022-23.
    train = df[df.year == 2022]
    validation = df[df.year == 2023]
    test = df[df.year == 2024]
    if any(part.empty for part in [train, validation, test]):
        raise ValueError('Need observations for 2022, 2023 and 2024.')

    # Response: percentage departure from prior 2-3 available district yields.
    # Baselines must already have been constructed without future yield data.
    comparisons = []
    for name, config in CONFIGS:
        model = build_model(config)
        model.fit(train[FEATURES], train.yield_change_pct)
        mae = mean_absolute_error(validation.yield_kg_ha,
                                  predict_yield(model, validation))
        comparisons.append({'candidate': name, 'validation_mae_kg_ha': float(mae)})
    best_index = int(np.argmin([r['validation_mae_kg_ha'] for r in comparisons]))
    best_name, best_config = CONFIGS[best_index]

    # Select using 2023 only, then refit on 2022 and 2023 before evaluating 2024.
    fit = df[df.year.isin([2022, 2023])]
    model = build_model(best_config)
    model.fit(fit[FEATURES], fit.yield_change_pct)
    predictions = predict_yield(model, test)
    actual = test.yield_kg_ha.to_numpy()
    # Below-baseline yield is the positive event; equality is negative.
    # Use a continuous risk score, NOT thresholded predictions, for ROC AUC.
    observed_event = (actual < test.baseline_yield_kg_ha.to_numpy()).astype(int)
    predicted_change_pct = model.predict(test[FEATURES])
    risk_score = -predicted_change_pct  # Higher means greater predicted shortfall.
    auc = (float(roc_auc_score(observed_event, risk_score))
           if np.unique(observed_event).size == 2 else None)

    # Training split importance is descriptive, not a causal effect or risk weight.
    split_importance = model[-1].feature_importances_
    # Held-out permutation importance: increase in yield MAE after shuffling
    # one factor, leaving the historical baseline and other factors unchanged.
    rng = np.random.default_rng(42)
    original_mae = mean_absolute_error(actual, predictions)
    importance_rows = []
    for feature_index, feature in enumerate(FEATURES):
        increases = []
        for repeat in range(100):
            shuffled = test.copy()
            shuffled[feature] = rng.permutation(test[feature].to_numpy())
            increases.append(mean_absolute_error(actual, predict_yield(model, shuffled))
                             - original_mae)
        importance_rows.append({
            'feature': feature,
            'training_split_importance_percent': float(100 * split_importance[feature_index]),
            'test_permutation_mae_increase_kg_ha': float(np.mean(increases)),
            'permutation_std_kg_ha': float(np.std(increases)),
        })
    importance = pd.DataFrame(importance_rows).sort_values(
        'test_permutation_mae_increase_kg_ha', ascending=False)

    result = {
        'selected_model': best_name,
        'below_baseline_discrimination': {
            'positive_event': 'Actual yield strictly below historical district baseline',
            'score': 'Negative predicted yield departure percentage; not a probability',
            'roc_auc': auc,
            'positive_districts': int(observed_event.sum()),
            'negative_districts': int(len(observed_event) - observed_event.sum()),
        },
        'feature_importance': importance.to_dict(orient='records'),
        'validation_comparison': comparisons,
        'gradient_boosting': evaluate(actual, predictions),
        'historical_baseline': evaluate(actual, test.baseline_yield_kg_ha.to_numpy()),
        'limitation': 'Three label years; reused test year. Exploratory, not independent final validation.',
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'gradient_boosting_metrics.json').write_text(json.dumps(result, indent=2))
    out = test[['district', 'year', 'baseline_yield_kg_ha', 'yield_kg_ha']].copy()
    out['predicted_yield_kg_ha'] = predictions
    out['predicted_yield_change_pct'] = predicted_change_pct
    out['observed_below_baseline'] = observed_event
    out['below_baseline_risk_score'] = risk_score
    out['absolute_error_kg_ha'] = np.abs(predictions - actual)
    out['absolute_percentage_error'] = 100 * np.abs(predictions - actual) / actual
    out['within_10_percent'] = out.absolute_percentage_error <= 10
    out.to_csv(output_dir / 'gradient_boosting_predictions.csv', index=False)
    pd.DataFrame(comparisons).to_csv(output_dir / 'validation_comparison.csv', index=False)
    importance.to_csv(output_dir / 'feature_importance.csv', index=False)
    if auc is not None:
        false_positive_rate, true_positive_rate, thresholds = roc_curve(
            observed_event, risk_score)
        pd.DataFrame({
            'false_positive_rate': false_positive_rate,
            'true_positive_rate': true_positive_rate,
            'risk_score_threshold': thresholds,
        }).to_csv(output_dir / 'roc_curve.csv', index=False)
    else:
        # AUC requires both classes; remove any stale output from an older run.
        (output_dir / 'roc_curve.csv').unlink(missing_ok=True)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parent / 'Tamil_Nadu_Rice_Model_Dataset.csv')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'gradient_results')
    args = parser.parse_args()
    main(args.data, args.output_dir)
