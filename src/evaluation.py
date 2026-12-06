"""
Reusable evaluation and plotting functions.
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

def plot_prediction_uncertainty_samples(y_true, pred_means, pred_stds, titles, target_name, unit_prefix="", unit_suffix="", num_samples=4):
    """
    Plots the posterior predictive PDF for a subset of test samples to visualize
    prediction uncertainty and 95% credible intervals.
    """

    # Select spaced samples to cover low, medium, and high outcomes
    sorted_indices = np.argsort(y_true)
    sample_indices = [sorted_indices[int(i)] for i in np.linspace(0, len(y_true) - 1, num_samples)]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    for i, idx in enumerate(sample_indices):
        ax = axes[i]
        mu = pred_means[idx]
        sigma = pred_stds[idx]
        true_val = y_true[idx]
        movie_title = titles[idx]

        # Define x-axis range around prediction
        x = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 1000)
        y_pdf = stats.norm.pdf(x, mu, sigma)

        # Plot PDF
        ax.plot(x, y_pdf, label="Posterior Predictive PDF", color="darkblue", linewidth=2)

        # Shade 95% Credible Interval
        ci_lower = mu - 1.96 * sigma
        ci_upper = mu + 1.96 * sigma
        x_ci = np.linspace(ci_lower, ci_upper, 500)
        y_ci = stats.norm.pdf(x_ci, mu, sigma)
        ax.fill_between(x_ci, y_ci, color="skyblue", alpha=0.4, label="95% Credible Interval")

        # Draw True Value
        ax.axvline(true_val, color="red", linestyle="--", linewidth=2, label=f"Actual: {unit_prefix}{true_val:.2f}{unit_suffix}")
        ax.axvline(mu, color="darkblue", linestyle=":", linewidth=2, label=f"Expected: {unit_prefix}{mu:.2f}{unit_suffix}")

        ax.set_title(f"{movie_title}", fontsize=12, fontweight="bold")
        ax.set_xlabel(target_name)
        ax.set_ylabel("Probability Density")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()

def evaluate_interval_coverage(y_true, pred_means, pred_stds, model_name):
    """
    Calculates the percentage of actual test outcomes that fall inside the model's 
    95% predictive intervals (mean +/- 1.96 * std).
    """

    lower_bounds = pred_means - 1.96 * pred_stds
    upper_bounds = pred_means + 1.96 * pred_stds

    # Determine if actual values fall within the bounds
    inside_interval = (y_true >= lower_bounds) & (y_true <= upper_bounds)
    coverage = np.mean(inside_interval) * 100

    print(f"{model_name} Prediction Uncertainty Evaluation")
    print(f"Total Test Samples: {len(y_true)}")
    print(f"Theoretical Target: 95.00%")
    print(f"Empirical Coverage: {coverage:.2f}%")
    print(f"Calibration Status: {'Well-Calibrated' if abs(coverage - 95.0) <= 2.0 else 'Slightly Miscalibrated'}\n")

    return coverage, lower_bounds, upper_bounds
