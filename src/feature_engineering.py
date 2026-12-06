"""
Feature engineering and chronological data splitting.
"""

import pandas as pd
import numpy as np
import ast
from collections import defaultdict

def extract_genres(value):
    """
    Converts the genres column into a list of genre names.
    """

    if pd.isna(value):
        return []

    try:
        genres = ast.literal_eval(value)

        if isinstance(genres, list):
            return [
                genre["name"]
                for genre in genres
                if isinstance(genre, dict) and "name" in genre
            ]

    except (ValueError, SyntaxError, TypeError):
        pass

    return []

def add_historical_features(df, entity_col, target_col, prefix, smoothing_k=5):
    """
    Add leakage-safe historical performance features.
    Historical information comes only from movies released in strictly earlier calendar years.
    Returns a copy of the given dataframe df with three historical features added.
    """

    result = df.copy()
    result[target_col] = pd.to_numeric(result[target_col], errors="coerce")
    result["release_year"] = pd.to_datetime(result["release_date"], errors="coerce").dt.year

    # Entity-level historical totals and counts
    entity_sums = defaultdict(float)
    entity_counts = defaultdict(int)

    # Overall historical totals and counts
    global_sum = 0.0
    global_count = 0

    # Output arrays
    historical_averages = np.zeros(len(result))
    historical_counts = np.zeros(len(result))
    entities_with_history = np.zeros(len(result))

    # Work with positional indices to preserve row alignment
    valid_years = sorted(result["release_year"].dropna().unique())

    # Compute global baseline statistics across all non-null years as a cold-start fallback
    all_valid_targets = result[target_col].dropna()
    global_backup_prior = all_valid_targets.mean() if len(all_valid_targets) > 0 else 0.0

    for year in valid_years:
        year_mask = result["release_year"] == year
        year_positions = np.flatnonzero(year_mask.to_numpy())

        # Overall average from strictly earlier years acts as our highly informed dynamic prior
        if global_count > 0:
            global_mean = global_sum / global_count
        else:
            # If no earlier years exist in training history, fall back to overall dataset average
            global_mean = global_backup_prior

        # First calculate features for all movies in this year
        for pos in year_positions:
            entities = result.iloc[pos][entity_col]

            if not isinstance(entities, list):
                entities = []

            # Remove duplicate IDs
            entities = list(dict.fromkeys(entities))

            entity_scores = []
            entity_previous_counts = []
            entities_with_previous_movies = 0

            for entity_id in entities:
                n = entity_counts[entity_id]
                total = entity_sums[entity_id]

                if n > 0:
                    entity_mean = total / n
                    entities_with_previous_movies += 1
                else:
                    entity_mean = global_mean

                # Smoothed historical average
                smoothed_mean = (n * entity_mean + smoothing_k * global_mean) / (n + smoothing_k)
                entity_scores.append(smoothed_mean)
                entity_previous_counts.append(n)

            # Average the entity-level scores
            if len(entity_scores) > 0:
                historical_averages[pos] = np.mean(entity_scores)
                historical_counts[pos] = np.mean(entity_previous_counts)
            else:
                # If there are no associated entities, use overall historical mean up to this year
                historical_averages[pos] = global_mean
                historical_counts[pos] = 0

            entities_with_history[pos] = entities_with_previous_movies

        # Update historical records using this year's outcomes
        for pos in year_positions:
            target = result.iloc[pos][target_col]

            if pd.isna(target):
                continue

            global_sum += target
            global_count += 1

            entities = result.iloc[pos][entity_col]

            if not isinstance(entities, list):
                entities = []

            for entity_id in set(entities):
                entity_sums[entity_id] += target
                entity_counts[entity_id] += 1

    result[f"{prefix}_history_avg"] = historical_averages
    result[f"{prefix}_history_count"] = historical_counts
    result[f"{prefix}_entities_with_history"] = entities_with_history

    return result

def chronological_split(data):
    """
    Split movies by release date, keeping movies released on the same date in the same split.
    """

    data = data.sort_values("release_date").copy()

    unique_dates = np.array(sorted(data["release_date"].unique()))

    cutoff_1 = unique_dates[int(len(unique_dates) * 0.70)]
    cutoff_2 = unique_dates[int(len(unique_dates) * 0.85)]

    train = data[data["release_date"] < cutoff_1].copy()
    validation = data[
        (data["release_date"] >= cutoff_1) &
        (data["release_date"] < cutoff_2)
    ].copy()
    test = data[data["release_date"] >= cutoff_2].copy()

    return train, validation, test

def prepare_features(train, validation, test, min_language_count=50, additional_continuous_columns=None):
    """
    Prepares features for a model. Imputes missing values and encodes predictors.
    """
    
    # Work on copies so the original data is unchanged
    train = train.copy()
    validation = validation.copy()
    test = test.copy()

    # Original continuous features used by both models
    base_continuous_columns = [
        "budget_log",
        "runtime",
        "release_year",
        "month_sin",
        "month_cos",
        "cast_size"
    ]

    continuous_columns = base_continuous_columns + (additional_continuous_columns or [])

    binary_columns = [
        "budget_missing",
        "runtime_missing"
    ]

    # Calculate imputation values from training data
    columns_to_impute = continuous_columns

    imputation_values = {
        col: train[col].median()
        for col in columns_to_impute
    }

    for data in [train, validation, test]:
        for col in columns_to_impute:
            data[col] = data[col].fillna(imputation_values[col])

    # Group uncommon languages
    language_counts = train["original_language"].value_counts()

    common_languages = language_counts[language_counts >= min_language_count].index.tolist()

    def group_languages(data):
        data["language_group"] = data["original_language"].where(
            data["original_language"].isin(common_languages),
            "Other"
        )
        return data

    train = group_languages(train)
    validation = group_languages(validation)
    test = group_languages(test)

    # Create genre indicators
    # Learn the genre categories from training data only
    genre_categories = sorted({
        genre
        for genre_list in train["genres_list"]
        for genre in genre_list
    })

    def create_genre_features(data):
        result = pd.DataFrame(index=data.index)

        for genre in genre_categories:
            result["genre_" + genre] = data["genres_list"].apply(
                lambda genres: int(genre in genres)
            )

        return result

    train_genres = create_genre_features(train)
    validation_genres = create_genre_features(validation)
    test_genres = create_genre_features(test)

    # Create language indicators
    train_language = pd.get_dummies(
        train["language_group"],
        prefix="language",
        dtype=int
    )

    validation_language = pd.get_dummies(
        validation["language_group"],
        prefix="language",
        dtype=int
    )

    test_language = pd.get_dummies(
        test["language_group"],
        prefix="language",
        dtype=int
    )

    # Use the training language columns for all datasets
    language_columns = train_language.columns

    validation_language = validation_language.reindex(
        columns=language_columns,
        fill_value=0
    )

    test_language = test_language.reindex(
        columns=language_columns,
        fill_value=0
    )

    # Drop English as our reference category
    reference_language = "language_en"

    if reference_language in language_columns:
        train_language = train_language.drop(columns=[reference_language])
        validation_language = validation_language.drop(columns=[reference_language])
        test_language = test_language.drop(columns=[reference_language])
    elif len(language_columns) > 0:
        # Fallback to dropping first alphabetically if language_en is absent
        fallback_ref = language_columns[0]
        train_language = train_language.drop(columns=[fallback_ref])
        validation_language = validation_language.drop(columns=[fallback_ref])
        test_language = test_language.drop(columns=[fallback_ref])

    # Combine all predictors
    def combine_features(data, genre_features, language_features):
        continuous = data[continuous_columns].copy()
        binary = data[binary_columns].copy()

        return pd.concat(
            [continuous, binary, genre_features, language_features],
            axis=1
        ).astype(float)

    X_train = combine_features(train, train_genres, train_language)
    X_val = combine_features(validation, validation_genres, validation_language)
    X_test = combine_features(test, test_genres, test_language)

    # Standardize continuous predictors
    means = X_train[continuous_columns].mean()
    stds = X_train[continuous_columns].std()
    stds = stds.replace(0, 1)

    X_train[continuous_columns] = (X_train[continuous_columns] - means) / stds
    X_val[continuous_columns] = (X_val[continuous_columns] - means) / stds
    X_test[continuous_columns] = (X_test[continuous_columns] - means) / stds

    # Add intercept
    for X in [X_train, X_val, X_test]:
        X.insert(0, "intercept", 1.0)

    preprocessing_info = {
        "medians": imputation_values,
        "continuous_means": means,
        "continuous_stds": stds,
        "genre_categories": genre_categories,
        "common_languages": common_languages,
        "feature_names": X_train.columns.tolist()
    }

    return X_train, X_val, X_test, preprocessing_info
