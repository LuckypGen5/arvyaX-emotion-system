from __future__ import annotations

from pathlib import Path
from typing import Tuple
import re
import pandas as pd

TEXT_COL = 'journal_text'
META_COLS = [
    'ambience_type',
    'duration_min',
    'sleep_hours',
    'energy_level',
    'stress_level',
    'time_of_day',
    'previous_day_mood',
    'face_emotion_hint',
    'reflection_quality',
]
TARGET_STATE = 'emotional_state'
TARGET_INTENSITY = 'intensity'
ID_COL = 'id'


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'File not found: {path}')
    if path.suffix.lower() in {'.xlsx', '.xls'}:
        return pd.read_excel(path)
    if path.suffix.lower() == '.csv':
        return pd.read_csv(path)
    raise ValueError(f'Unsupported file type: {path.suffix}')


def normalize_text(text: object) -> str:
    if pd.isna(text):
        return ''
    text = str(text).strip().lower()
    text = text.replace('teh', 'the')
    text = re.sub(r'[^a-z0-9_\s\.!\?,-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[TEXT_COL] = out.get(TEXT_COL, '').apply(normalize_text)
    out['text_len'] = out[TEXT_COL].str.len()
    out['word_count'] = out[TEXT_COL].str.split().str.len().fillna(0)
    out['ellipsis_flag'] = out[TEXT_COL].str.contains(r'\.\.\.', regex=True, na=False).astype(int)
    out['short_text_flag'] = (out['word_count'] <= 3).astype(int)
    out['conflict_phrase_flag'] = out[TEXT_COL].str.contains(
        r"but|though|however|at the same time|split between|both|conflicted|can't tell|in between|half",
        regex=True,
        na=False,
    ).astype(int)
    out['urgent_phrase_flag'] = out[TEXT_COL].str.contains(
        r'overwhelmed|too much|cannot|can\'t handle|heavy|emotionally tired|racing|flooded',
        regex=True,
        na=False,
    ).astype(int)

    for col in META_COLS:
        if col not in out.columns:
            out[col] = pd.NA

    numeric_cols = ['duration_min', 'sleep_hours', 'energy_level', 'stress_level']
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors='coerce')

    categorical_cols = [c for c in META_COLS if c not in numeric_cols]
    for col in categorical_cols:
        out[col] = out[col].astype('string').fillna('missing').str.strip().str.lower()

    out['missing_meta_count'] = out[META_COLS].isna().sum(axis=1)
    return out


def split_xy(df: pd.DataFrame, include_targets: bool = True) -> Tuple[pd.DataFrame, pd.Series | None, pd.Series | None]:
    feature_cols = [TEXT_COL] + META_COLS + [
        'text_len', 'word_count', 'ellipsis_flag', 'short_text_flag',
        'conflict_phrase_flag', 'urgent_phrase_flag', 'missing_meta_count'
    ]
    X = df[feature_cols].copy()
    y_state = df[TARGET_STATE].copy() if include_targets and TARGET_STATE in df.columns else None
    y_intensity = df[TARGET_INTENSITY].copy() if include_targets and TARGET_INTENSITY in df.columns else None
    return X, y_state, y_intensity
