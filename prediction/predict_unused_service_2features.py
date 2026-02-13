#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Predict unused service style based on 2-feature exact matching.

Purpose:
- Load test data and lag statistics from out_2_style/
- For each test point, match 2 lag features exactly (service_style and scorer)
- Predict service styles that won't come (15% or lower probability)
- Output prediction results using Majority Voting V2 ensemble method
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

# Configuration
BASE_DIR = Path(__file__).parent
OUT_2_STYLE_DIR = BASE_DIR / "out_2_style"
TEST_DIR = BASE_DIR / "test"
RESULTS_DIR = BASE_DIR / "prediction_results"
RESULTS_DIR.mkdir(exist_ok=True)

HARIMOTO_ID = 1


def load_lag_statistics(lag: int) -> pd.DataFrame:
    """
    Load statistics for a specific lag from out_2_style/ directory.

    Args:
        lag: Lag number (1, 2, 3, 4, or 5)

    Returns:
        DataFrame with statistics
    """
    csv_path = OUT_2_STYLE_DIR / f"out_2_style_lag{lag}.csv"

    if not csv_path.exists():
        print(f"Warning: {csv_path} not found")
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    print(f"Loaded lag{lag} statistics: {len(df)} patterns")

    return df


def load_all_lag_statistics(max_lag: int = 5) -> Dict[int, pd.DataFrame]:
    """
    Load statistics for all lags (1 to max_lag).

    Args:
        max_lag: Maximum lag number (default 5)

    Returns:
        Dict mapping lag number -> DataFrame
    """
    print(f"Loading lag statistics from out_2_style/ (lag 1 to {max_lag})...")

    all_stats = {}
    for lag in range(1, max_lag + 1):
        all_stats[lag] = load_lag_statistics(lag)

    return all_stats


def load_test_data() -> pd.DataFrame:
    """
    Load and combine test CSV files.

    Returns:
        Combined test DataFrame
    """
    print("\nLoading test data...")

    csv_files = list(TEST_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {TEST_DIR}")

    print(f"Found {len(csv_files)} CSV files in test/")

    dfs = []
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        df['source_file'] = csv_file.name
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values(['game', 'turn']).reset_index(drop=True)

    print(f"Loaded {len(combined)} points from test data")

    return combined


def determine_scorer(winner: int) -> str:
    """Determine if Harimoto scored or opponent scored."""
    if winner == HARIMOTO_ID:
        return 'harimoto'
    else:
        return 'opponent'


def add_features_to_test_data(df: pd.DataFrame) -> pd.DataFrame:
    """Add features to test DataFrame."""
    print("\nAdding features to test data...")

    # Scorer
    df['scorer'] = df['winner'].apply(determine_scorer)

    return df


def add_lag_features_to_test_data(df: pd.DataFrame, max_lag: int = 5) -> pd.DataFrame:
    """
    Add lag features for Harimoto serves in test data (2 features only).

    Args:
        df: Test DataFrame
        max_lag: Maximum lag to compute

    Returns:
        DataFrame with lag features
    """
    print(f"\nAdding lag features (lag 1 to {max_lag}) to test data...")

    # Initialize lag columns (only 2 features)
    for lag in range(1, max_lag + 1):
        df[f'lag{lag}_service_style'] = None
        df[f'lag{lag}_scorer'] = None

    # Process each game
    for game_id in df['game'].unique():
        game_mask = df['game'] == game_id
        game_df = df[game_mask].copy()

        # Get only Harimoto serves in this game
        harimoto_mask = game_df['service_right'] == HARIMOTO_ID
        harimoto_indices = game_df[harimoto_mask].index.tolist()

        # For each Harimoto serve, find lag features
        for i, idx in enumerate(harimoto_indices):
            # For each lag
            for lag in range(1, max_lag + 1):
                # Check if we have enough previous Harimoto serves
                if i >= lag:
                    prev_idx = harimoto_indices[i - lag]
                    prev_row = df.loc[prev_idx]

                    df.at[idx, f'lag{lag}_service_style'] = prev_row['service_style']
                    df.at[idx, f'lag{lag}_scorer'] = prev_row['scorer']

    return df


def match_pattern_for_point_with_ratio(
    point: pd.Series,
    lag_stats: pd.DataFrame,
    lag: int
) -> List[Dict]:
    """
    Match patterns for a test point and return unused service styles with ratios.

    Args:
        point: Test point (row from DataFrame)
        lag_stats: Statistics DataFrame for this lag
        lag: Lag number

    Returns:
        List of dicts with 'service_style' and 'ratio'
    """
    if lag_stats.empty:
        return []

    # Extract lag features from test point (only 2 features)
    lag_features = {
        'service_style': point.get(f'lag{lag}_service_style'),
        'scorer': point.get(f'lag{lag}_scorer')
    }

    # Check if all lag features exist
    if any(pd.isna(v) for v in lag_features.values()):
        return []

    # Find matching patterns (exact match on 2 features)
    matches = []

    for _, row in lag_stats.iterrows():
        # Check if 2 features match exactly
        if (row[f'lag{lag}_service_style'] == lag_features['service_style'] and
            row[f'lag{lag}_scorer'] == lag_features['scorer']):

            # Store matched pattern with ratio
            matches.append({
                'service_style': int(row['service_style']),
                'ratio': float(row['ratio'])
            })

    # If no matches, return empty list
    if not matches:
        return []

    # Find the minimum ratio
    min_ratio = min(m['ratio'] for m in matches)

    # Return only service_styles with the minimum ratio (with ratio info)
    lowest_matches = [m for m in matches if m['ratio'] == min_ratio]

    return lowest_matches


def predict_unused_services_ensemble(
    test_df: pd.DataFrame,
    all_lag_stats: Dict[int, pd.DataFrame],
    max_lag: int = 5
) -> pd.DataFrame:
    """
    Predict unused service styles using Majority Voting V2 ensemble.

    Args:
        test_df: Test DataFrame with lag features
        all_lag_stats: Statistics for all lags
        max_lag: Maximum lag to use (default 5)

    Returns:
        DataFrame with predictions
    """
    print(f"\nPredicting unused service styles (ensemble: majority_voting_v2, max_lag: {max_lag})...")

    results = []

    # Filter for Harimoto serves only
    harimoto_serves = test_df[test_df['service_right'] == HARIMOTO_ID].copy()
    print(f"Processing {len(harimoto_serves)} Harimoto serves...")

    # Unrestricted approach - no filtering to test data styles
    # valid_styles = set(harimoto_serves['service_style'].dropna().unique())
    # print(f"Valid service styles in test data: {sorted(valid_styles)}")

    for idx, point in harimoto_serves.iterrows():
        actual_style = int(point['service_style'])

        # Get predictions with ratios for all lags
        matches_by_lag = {}
        styles_by_lag = {}
        for lag in range(1, max_lag + 1):
            if lag in all_lag_stats:
                all_matches = match_pattern_for_point_with_ratio(point, all_lag_stats[lag], lag)
                # Unrestricted approach - no filtering
                matches_by_lag[lag] = all_matches
                styles_by_lag[lag] = [m['service_style'] for m in all_matches]
            else:
                matches_by_lag[lag] = []
                styles_by_lag[lag] = []

        # Get all unique styles
        all_styles = set()
        for styles in styles_by_lag.values():
            all_styles.update(styles)

        # Count votes for each style
        style_votes = {}
        for style in all_styles:
            votes = sum(1 for styles in styles_by_lag.values() if style in styles)
            style_votes[style] = votes

        # Count how many lags have predictions
        num_lags_with_predictions = sum(1 for styles in styles_by_lag.values() if len(styles) > 0)

        # Majority Voting V2 logic
        if num_lags_with_predictions >= 2:
            # Check if any style has 2+ votes
            high_confidence = [style for style, votes in style_votes.items() if votes >= 2]

            if high_confidence:
                # Use majority voting
                predicted_unused = high_confidence
            else:
                # No 2+ votes: select the one(s) with lowest ratio across all lags
                all_candidates = []
                for matches in matches_by_lag.values():
                    all_candidates.extend(matches)

                if all_candidates:
                    min_ratio = min(c['ratio'] for c in all_candidates)
                    predicted_unused = [c['service_style'] for c in all_candidates if c['ratio'] == min_ratio]
                else:
                    predicted_unused = []
        elif num_lags_with_predictions == 1:
            # Single lag: use it directly
            for styles in styles_by_lag.values():
                if styles:
                    predicted_unused = styles
                    break
        else:
            predicted_unused = []

        matched_lags = [lag for lag, styles in styles_by_lag.items() if styles]
        matched_lag = ','.join(map(str, matched_lags)) if matched_lags else None

        # Check if prediction is correct
        # Correct if actual_style is NOT in predicted_unused list
        is_correct = (actual_style not in predicted_unused) if predicted_unused else None

        results.append({
            'game': point['game'],
            'turn': point['turn'],
            'actual_service_style': actual_style,
            'predicted_unused_styles': predicted_unused,
            'matched_lag': matched_lag,
            'is_correct': is_correct,
            'num_predictions': len(predicted_unused),
            'ensemble_method': 'majority_voting_v2'
        })

    results_df = pd.DataFrame(results)

    return results_df


def evaluate_predictions(results_df: pd.DataFrame):
    """
    Evaluate prediction results.

    Args:
        results_df: DataFrame with predictions
    """
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)

    # Filter for points where predictions were made
    with_predictions = results_df[results_df['num_predictions'] > 0].copy()

    if len(with_predictions) == 0:
        print("\nNo predictions made (no matching patterns found)")
        return

    total_points = len(results_df)
    total_with_pred = len(with_predictions)
    correct = with_predictions['is_correct'].sum()
    accuracy = correct / total_with_pred if total_with_pred > 0 else 0
    recall = total_with_pred / total_points if total_points > 0 else 0

    print(f"\nTotal test points: {total_points}")
    print(f"Points with predictions: {total_with_pred}")
    print(f"Points without predictions: {total_points - total_with_pred}")
    
    # Overall precision (全体の不使用予測精度)
    overall_precision = correct / total_points if total_points > 0 else 0
    print(f"\nOverall Precision (全体の不使用予測精度): {overall_precision:.4f} ({overall_precision*100:.2f}%)")
    print(f"  - 正しく予測できた数 / 全体のポイント数")
    print(f"  - {correct}/{total_points}")
    
    print(f"\nRecall (再現率): {recall:.4f} ({recall*100:.2f}%)")
    print(f"  - 予測できたポイント数 / 全体のポイント数")
    print(f"  - {total_with_pred}/{total_points}")
    print(f"\nAccuracy (正解率): {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  - 正しく予測できた数 / 予測できたポイント数")
    print(f"  - {correct}/{total_with_pred}")

    # Lag usage
    print(f"\nLag Usage:")
    lag_counts = with_predictions['matched_lag'].value_counts().sort_index()
    for lag, count in lag_counts.items():
        pct = count / total_with_pred * 100
        print(f"  Lag{lag}: {count} ({pct:.1f}%)")

    # Average number of predicted unused styles
    avg_predictions = with_predictions['num_predictions'].mean()
    print(f"\nAverage number of predicted unused styles: {avg_predictions:.2f}")

    # Distribution of num_predictions
    print(f"\nDistribution of number of predictions:")
    for num, count in with_predictions['num_predictions'].value_counts().sort_index().items():
        pct = count / total_with_pred * 100
        print(f"  {num} style(s): {count} ({pct:.1f}%)")


def save_results(results_df: pd.DataFrame):
    """Save prediction results to CSV."""
    output_path = RESULTS_DIR / "unused_service_predictions_2features.csv"

    # Convert list to string for CSV
    results_df_copy = results_df.copy()
    results_df_copy['predicted_unused_styles'] = results_df_copy['predicted_unused_styles'].apply(
        lambda x: str(x) if isinstance(x, list) else x
    )

    results_df_copy.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")


def main():
    """Main execution pipeline."""
    print("="*60)
    print("Unused Service Style Prediction (2 Features)")
    print("="*60)

    # 1. Load lag statistics
    all_lag_stats = load_all_lag_statistics()

    # 2. Load test data
    test_df = load_test_data()

    # 3. Add features
    test_df = add_features_to_test_data(test_df)

    # 4. Add lag features
    test_df = add_lag_features_to_test_data(test_df, max_lag=5)

    # 5. Predict unused services using Majority Voting V2
    results_df = predict_unused_services_ensemble(test_df, all_lag_stats, max_lag=5)

    # 6. Evaluate
    evaluate_predictions(results_df)

    # 7. Save results
    save_results(results_df)

    print("\n" + "="*60)
    print("Prediction Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
