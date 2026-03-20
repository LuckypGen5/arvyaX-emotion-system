from __future__ import annotations

import argparse
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split
import joblib

from src.data_utils import add_derived_features, read_table, split_xy, TARGET_INTENSITY, TARGET_STATE, ID_COL
from src.decision_engine import build_supportive_message, choose_action_and_time, uncertainty_flag
from src.modeling import evaluate_bundle, export_json, fit_models, predict_with_confidence, run_ablation


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
OUTPUT_DIR = ROOT / 'output'
OUTPUT_DIR.mkdir(exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='ArvyaX reflective emotion assignment pipeline')
    parser.add_argument('--train', default=str(DATA_DIR / 'train.xlsx'))
    parser.add_argument('--test', default=str(DATA_DIR / 'test.xlsx'))
    parser.add_argument('--random-state', type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_df = add_derived_features(read_table(args.train))
    test_df = add_derived_features(read_table(args.test))

    X, y_state, y_intensity = split_xy(train_df, include_targets=True)
    stratify_target = y_state if y_state.value_counts().min() >= 2 else None
    X_train, X_valid, ys_train, ys_valid, yi_train, yi_valid = train_test_split(
        X, y_state, y_intensity, test_size=0.2, random_state=args.random_state, stratify=stratify_target
    )

    bundle = fit_models(X_train, ys_train, yi_train, include_metadata=True)
    metrics = evaluate_bundle(bundle, X_valid, ys_valid, yi_valid)
    export_json(metrics, str(OUTPUT_DIR / 'validation_metrics.json'))

    ablation = run_ablation(X, y_state, y_intensity, random_state=args.random_state)
    export_json(ablation, str(OUTPUT_DIR / 'ablation_results.json'))

    X_test, _, _ = split_xy(test_df, include_targets=False)
    pred_state, conf_state = predict_with_confidence(bundle.state_model, X_test)
    pred_intensity, conf_intensity = predict_with_confidence(bundle.intensity_model, X_test)

    predictions = test_df.copy()
    predictions['predicted_state'] = pred_state
    predictions['predicted_intensity'] = pred_intensity.astype(int)
    predictions['confidence'] = ((conf_state + conf_intensity) / 2).round(4)

    decisions = predictions.apply(choose_action_and_time, axis=1, result_type='expand')
    predictions[['what_to_do', 'when_to_do']] = decisions
    predictions['uncertain_flag'] = predictions.apply(uncertainty_flag, axis=1)
    predictions['supportive_message'] = predictions.apply(build_supportive_message, axis=1)

    final_cols = [
        ID_COL,
        'predicted_state',
        'predicted_intensity',
        'confidence',
        'uncertain_flag',
        'what_to_do',
        'when_to_do',
        'supportive_message',
    ]
    predictions[final_cols].to_csv(OUTPUT_DIR / 'predictions.csv', index=False)

    # validation failures for error analysis
    valid_eval = train_df.loc[X_valid.index].copy()
    valid_eval['predicted_state'] = bundle.state_model.predict(X_valid)
    valid_eval['predicted_intensity'] = bundle.intensity_model.predict(X_valid)
    s_conf = bundle.state_model.predict_proba(X_valid).max(axis=1)
    i_conf = bundle.intensity_model.predict_proba(X_valid).max(axis=1)
    valid_eval['confidence'] = ((s_conf + i_conf) / 2).round(4)
    valid_eval['state_correct'] = valid_eval[TARGET_STATE] == valid_eval['predicted_state']
    valid_eval['intensity_correct'] = valid_eval[TARGET_INTENSITY].astype(int) == valid_eval['predicted_intensity'].astype(int)
    valid_eval['error_type'] = valid_eval.apply(
        lambda r: 'both_wrong' if (not r['state_correct'] and not r['intensity_correct']) else (
            'state_wrong' if not r['state_correct'] else ('intensity_wrong' if not r['intensity_correct'] else 'correct')
        ),
        axis=1,
    )
    failure_cases = valid_eval[valid_eval['error_type'] != 'correct'].sort_values(['confidence', 'word_count']).head(10)
    failure_export_cols = [
        ID_COL, 'journal_text', 'stress_level', 'energy_level', 'time_of_day', 'previous_day_mood',
        'face_emotion_hint', 'reflection_quality', TARGET_STATE, 'predicted_state', TARGET_INTENSITY,
        'predicted_intensity', 'confidence', 'error_type'
    ]
    failure_cases[failure_export_cols].to_csv(OUTPUT_DIR / 'failure_cases.csv', index=False)

    joblib.dump(bundle.state_model, OUTPUT_DIR / 'state_model.joblib')
    joblib.dump(bundle.intensity_model, OUTPUT_DIR / 'intensity_model.joblib')

    print('Done.')
    print(f"Validation state accuracy: {metrics['state_accuracy']:.3f}")
    print(f"Validation intensity accuracy: {metrics['intensity_accuracy']:.3f}")
    print(f"Saved predictions to: {OUTPUT_DIR / 'predictions.csv'}")


if __name__ == '__main__':
    main()
