from __future__ import annotations

from typing import Tuple
import math
import pandas as pd


def choose_action_and_time(row: pd.Series) -> Tuple[str, str]:
    state = str(row['predicted_state']).lower()
    intensity = int(row['predicted_intensity'])
    stress = safe_int(row.get('stress_level'), default=3)
    energy = safe_int(row.get('energy_level'), default=3)
    time_of_day = str(row.get('time_of_day', 'afternoon')).lower()

    if state == 'overwhelmed':
        if intensity >= 4 or stress >= 4:
            return 'box_breathing', 'now'
        return 'light_planning', 'within_15_min'

    if state == 'restless':
        if energy >= 4:
            return 'movement', 'now'
        return 'grounding', 'within_15_min'

    if state == 'focused':
        if energy >= 3 and stress <= 3:
            return 'deep_work', 'now'
        return 'light_planning', 'within_15_min'

    if state == 'calm':
        if time_of_day in {'night', 'evening'}:
            return 'journaling', 'tonight'
        return 'deep_work' if energy >= 3 else 'light_planning', 'later_today'

    if state == 'mixed':
        if intensity >= 4 or stress >= 4:
            return 'grounding', 'now'
        if time_of_day in {'night', 'evening'}:
            return 'journaling', 'tonight'
        return 'journaling', 'later_today'

    if state == 'neutral':
        if time_of_day in {'night', 'evening'}:
            return 'rest', 'tonight'
        return 'light_planning', 'later_today'

    # safe fallback
    if intensity >= 4:
        return 'pause', 'now'
    return 'light_planning', 'later_today'


def build_supportive_message(row: pd.Series) -> str:
    state = str(row['predicted_state']).lower()
    action = row['what_to_do']
    when = row['when_to_do'].replace('_', ' ')
    intensity = int(row['predicted_intensity'])

    lead = {
        'overwhelmed': 'You seem overloaded right now.',
        'restless': 'You seem mentally jumpy right now.',
        'focused': 'You look close to a productive window.',
        'calm': 'You seem relatively settled right now.',
        'mixed': 'Your signals look a bit mixed right now.',
        'neutral': 'You seem mostly steady right now.',
    }.get(state, 'Your current state looks a bit uncertain.')

    tone = 'Let’s keep it simple.' if intensity >= 4 else 'A small next step is enough.'
    return f"{lead} {tone} Try {action.replace('_', ' ')} {when}."


def uncertainty_flag(row: pd.Series) -> int:
    low_conf = row['confidence'] < 0.55
    short_text = row.get('short_text_flag', 0) == 1
    conflict = row.get('conflict_phrase_flag', 0) == 1
    missing = row.get('missing_meta_count', 0) >= 2
    return int(low_conf or short_text or (conflict and row['confidence'] < 0.65) or missing)


def safe_int(value, default: int) -> int:
    try:
        if pd.isna(value):
            return default
        return int(float(value))
    except Exception:
        return default
