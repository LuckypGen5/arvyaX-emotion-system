from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data_utils import META_COLS, TEXT_COL


DERIVED_NUMERIC = [
    'duration_min', 'sleep_hours', 'energy_level', 'stress_level',
    'text_len', 'word_count', 'ellipsis_flag', 'short_text_flag',
    'conflict_phrase_flag', 'urgent_phrase_flag', 'missing_meta_count'
]
DERIVED_CATEGORICAL = [c for c in META_COLS if c not in {'duration_min', 'sleep_hours', 'energy_level', 'stress_level'}]


def text_selector(df: pd.DataFrame) -> pd.Series:
    return df[TEXT_COL].fillna('')


def build_preprocessor(include_metadata: bool = True) -> ColumnTransformer:
    transformers = [
        (
            'text',
            Pipeline([
                ('selector', FunctionTransformer(text_selector, validate=False)),
                ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=4000, sublinear_tf=True)),
            ]),
            [TEXT_COL],
        )
    ]
    if include_metadata:
        transformers.extend([
            (
                'num',
                Pipeline([
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler(with_mean=False)),
                ]),
                DERIVED_NUMERIC,
            ),
            (
                'cat',
                Pipeline([
                    ('imputer', SimpleImputer(strategy='most_frequent')),
                    ('ohe', OneHotEncoder(handle_unknown='ignore')),
                ]),
                DERIVED_CATEGORICAL,
            ),
        ])
    return ColumnTransformer(transformers=transformers, remainder='drop')


@dataclass
class ModelBundle:
    state_model: Pipeline
    intensity_model: Pipeline
    state_labels: List[str]
    intensity_labels: List[int]


def build_classifier(include_metadata: bool = True) -> Pipeline:
    return Pipeline([
        ('prep', build_preprocessor(include_metadata=include_metadata)),
        ('clf', LogisticRegression(max_iter=2000, class_weight='balanced')),
    ])


def fit_models(X_train: pd.DataFrame, y_state: pd.Series, y_intensity: pd.Series, include_metadata: bool = True) -> ModelBundle:
    state_model = build_classifier(include_metadata=include_metadata)
    intensity_model = build_classifier(include_metadata=include_metadata)
    state_model.fit(X_train, y_state)
    intensity_model.fit(X_train, y_intensity)
    return ModelBundle(
        state_model=state_model,
        intensity_model=intensity_model,
        state_labels=list(state_model.named_steps['clf'].classes_),
        intensity_labels=list(intensity_model.named_steps['clf'].classes_),
    )


def evaluate_bundle(bundle: ModelBundle, X_valid: pd.DataFrame, y_state: pd.Series, y_intensity: pd.Series) -> Dict:
    pred_state = bundle.state_model.predict(X_valid)
    pred_intensity = bundle.intensity_model.predict(X_valid)
    report = {
        'state_accuracy': float(accuracy_score(y_state, pred_state)),
        'state_macro_f1': float(f1_score(y_state, pred_state, average='macro')),
        'intensity_accuracy': float(accuracy_score(y_intensity, pred_intensity)),
        'intensity_macro_f1': float(f1_score(y_intensity, pred_intensity, average='macro')),
        'state_report': classification_report(y_state, pred_state, zero_division=0, output_dict=True),
        'intensity_report': classification_report(y_intensity, pred_intensity, zero_division=0, output_dict=True),
    }
    return report


def run_ablation(X: pd.DataFrame, y_state: pd.Series, y_intensity: pd.Series, random_state: int = 42) -> Dict[str, Dict]:
    stratify_target = y_state if y_state.value_counts().min() >= 2 else None
    X_train, X_valid, ys_train, ys_valid, yi_train, yi_valid = train_test_split(
        X, y_state, y_intensity, test_size=0.2, random_state=random_state, stratify=stratify_target
    )
    results = {}
    for name, include_metadata in [('text_only', False), ('text_plus_metadata', True)]:
        bundle = fit_models(X_train, ys_train, yi_train, include_metadata=include_metadata)
        results[name] = evaluate_bundle(bundle, X_valid, ys_valid, yi_valid)
    return results


def predict_with_confidence(model: Pipeline, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    probs = model.predict_proba(X)
    preds = model.classes_[np.argmax(probs, axis=1)]
    conf = probs.max(axis=1)
    return preds, conf


def export_json(data: Dict, path: str) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
