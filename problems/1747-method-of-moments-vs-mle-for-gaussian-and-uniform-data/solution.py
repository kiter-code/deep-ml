import numpy as np


def mom_gaussian(y):
    y = np.asarray(y, dtype=float)

    mu1 = np.mean(y)
    mu2 = np.mean(y ** 2)

    mean = mu1
    variance = mu2 - mu1 ** 2

    return float(mean), float(variance)


def mle_gaussian(y):
    y = np.asarray(y, dtype=float)

    mean = np.mean(y)
    variance = np.mean((y - mean) ** 2)

    return float(mean), float(variance)


def mom_uniform(y):
    y = np.asarray(y, dtype=float)

    mu1 = np.mean(y)
    mu2 = np.mean(y ** 2)

    variance = mu2 - mu1 ** 2

    theta1 = mu1 - np.sqrt(3 * variance)
    theta2 = mu1 + np.sqrt(3 * variance)

    return float(theta1), float(theta2)


def mle_uniform(y):
    y = np.asarray(y, dtype=float)

    theta1 = np.min(y)
    theta2 = np.max(y)

    return float(theta1), float(theta2)


def uniform_loglik(theta1, theta2, y):
    y = np.asarray(y, dtype=float)

    if theta2 <= theta1:
        return float('-inf')

    if np.any(y < theta1) or np.any(y > theta2):
        return float('-inf')

    n = len(y)

    loglik = -n * np.log(theta2 - theta1)

    return float(loglik)