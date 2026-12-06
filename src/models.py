"""
Bayesian linear regression model, initialization, and metrics.
"""

import numpy as np


def initialize_bayesian_regression(X_train, y_train, prior_variance=2.0):
    """
    Calculate initial Bayesian linear regression parameters.
    X_train should have an intercept column in position 0.
    Predictors must already be preprocessed.
    The target is standardized using training data only.
    """

    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train, dtype=float)

    n, p = X.shape

    # Standardize the target using training data only
    y_mean = np.mean(y)
    y_std = np.std(y, ddof=1)
    y_standardized = (y - y_mean) / y_std

    # Estimate residual noise variance using OLS
    beta_ols, _, rank, _ = np.linalg.lstsq(X, y_standardized, rcond=None)

    residuals = y_standardized - X @ beta_ols

    sigma_squared = np.sum(residuals ** 2) / (n - rank)

    # Set prior mean to zero
    mu_0 = np.zeros(p)

    # Set diagonal prior covariance
    prior_covariance = np.eye(p) * prior_variance

    # Give the intercept a wider prior
    prior_covariance[0, 0] = 100 * prior_variance

    return {
        "mu_0": mu_0,
        "sigma_0": prior_covariance,
        "sigma_squared": sigma_squared,
        "y_mean": y_mean,
        "y_std": y_std,
        "beta_ols": beta_ols
    }

class BayesianLinearRegression:
    def __init__(self, prior_mean, prior_covariance, noise_variance):
        self.mu_0 = np.asarray(prior_mean, dtype=float)
        self.sigma_0 = np.asarray(prior_covariance, dtype=float)

        self.noise_variance = float(noise_variance)

        self.mu_n = None
        self.sigma_n = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        n, p = X.shape

        if len(self.mu_0) != p:
            raise ValueError("Incorrect prior mean dimensions")

        if self.sigma_0.shape != (p, p):
            raise ValueError("Incorrect prior covariance dimensions")

        if self.noise_variance <= 0:
            raise ValueError("Noise variance must be positive")

        # Prior precision
        prior_precision = np.linalg.solve(self.sigma_0, np.eye(p))

        # Posterior precision
        posterior_precision = prior_precision + (X.T @ X) / self.noise_variance

        # Posterior covariance
        self.sigma_n = np.linalg.solve(posterior_precision, np.eye(p))

        # Posterior mean
        posterior_information = prior_precision @ self.mu_0 + (X.T @ y) / self.noise_variance
        self.mu_n = np.linalg.solve(posterior_precision, posterior_information)

        return self

    def predict(self, X):
        if self.mu_n is None:
            raise ValueError("Model has not been fitted")

        X = np.asarray(X, dtype=float)

        # Predictive mean
        mean = X @ self.mu_n

        # Predictive variance
        variance = self.noise_variance + np.sum((X @ self.sigma_n) * X, axis=1)

        std = np.sqrt(variance)

        return mean, std

    def credible_intervals(self, y_mean=0, y_std=1):
        posterior_std = np.sqrt(np.diag(self.sigma_n))

        lower = self.mu_n - 1.96 * posterior_std
        upper = self.mu_n + 1.96 * posterior_std

        # Convert coefficients from standardized-target scale back to the original target scale
        lower = lower * y_std
        upper = upper * y_std

        # The intercept also needs the target mean added back
        lower[0] += y_mean
        upper[0] += y_mean

        return lower, upper

def calculate_r_squared(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    return 1 - (ss_res / ss_tot)
