"""
Data-parsing and ID-handling helpers for the movie datasets.
"""

import pandas as pd
import ast
import json

def parse_json_list(value):
    """
    Converts a string representation of a list of dictionaries into a Python list.
    Returns an empty list for missing or invalid values.
    """

    if isinstance(value, list):
        return value

    if not isinstance(value, str) or not value.strip():
        return []

    try:
        result = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        try:
            result = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []

    return result if isinstance(result, list) else []

def normalize_id(value):
    if pd.isna(value):
        return None

    try:
        return str(int(float(value)))
    except (ValueError, TypeError):
        return str(value).strip()

def extract_entity_ids(items, key="id", limit=None):
    """
    Extracts unique entity IDs from a list of dictionaries.
    Optionally restrict to the first `limit` entities.
    """

    ids = []

    for item in items:
        if not isinstance(item, dict):
            continue

        entity_id = normalize_id(item.get(key))

        if entity_id is not None:
            ids.append(entity_id)

        if limit is not None and len(ids) >= limit:
            break

    return list(dict.fromkeys(ids))

def extract_director_ids(crew):
    """
    Extracts unique director IDs from a list of crew members.
    """

    director_ids = []

    for person in crew:
        if not isinstance(person, dict):
            continue

        if str(person.get("job", "")).strip().lower() == "director":
            person_id = normalize_id(person.get("id"))

            if person_id is not None:
                director_ids.append(person_id)

    return list(dict.fromkeys(director_ids))
