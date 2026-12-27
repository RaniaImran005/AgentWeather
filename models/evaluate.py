"""RMSE, MAE and R2, including a circular version for wind direction."""
import numpy as np


def score(actual, predicted, circular=False):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    errors = predicted - actual
    if circular:
        errors = (errors + 180) % 360 - 180          # 359 vs 1 degree is 2 degrees apart
        r2 = np.nan
    else:
        r2 = 1 - np.sum(errors ** 2) / np.sum((actual - actual.mean()) ** 2)
    return {"mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors ** 2))), "r2": float(r2)}