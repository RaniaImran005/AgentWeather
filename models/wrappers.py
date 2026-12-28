"""One interface for every model family: predict(history) -> one value per row.

`history` is a table of consecutive hourly features. The value on row t is the
forecast for t + 24 hours. Rows without enough history give NaN.
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

LOOKBACK = 24


def as_wrapper(model):
    """Models saved by the old training script are plain scikit-learn objects."""
    if isinstance(model, dict):                      # old wind direction format
        return Circular(as_wrapper(model["sin_model"]), as_wrapper(model["cos_model"]))
    if hasattr(model, "feature_names_in_"):
        return Tabular(model, list(model.feature_names_in_))
    return model


def hourly(history, columns):
    """Columns on a gap-free hourly index, for the sequence-based models."""
    frame = history.set_index(pd.to_datetime(history["timestamp"]))[columns].astype(float)
    full = pd.date_range(frame.index.min(), frame.index.max(), freq="h")
    return frame.reindex(full), frame.index


class Persistence:
    """Naive baseline: the value 24 hours before the hour being forecast."""

    def __init__(self, column):
        self.column = column

    def predict(self, history):
        return history[self.column].to_numpy(float)


class Tabular:
    """Ridge or Random Forest."""

    def __init__(self, estimator, features):
        self.estimator, self.features = estimator, features

    def predict(self, history):
        X = history[self.features]
        complete = X.notna().all(axis=1).to_numpy()
        result = np.full(len(X), np.nan)
        if complete.any():
            result[complete] = self.estimator.predict(X[complete])
        return result


class Sarimax:
    """Regression on a few inputs, with errors that repeat every 24 hours.

    The only autoregressive lag is 24 rows, so a forecast never uses a value
    that was not yet observed when it was made.
    """

    def __init__(self, column, exog):
        self.column, self.exog = column, exog

    def _model(self, history):
        frame, original = hourly(history, list(dict.fromkeys(self.exog + [self.column])))
        endog = frame[self.column].shift(-24)        # row t holds the value at t + 24
        exog = frame[self.exog].ffill().bfill()
        # an input can be constant over a short window (no rain for days), which the
        # start-up check rejects even though the fitted model can still be applied
        model = SARIMAX(endog, exog=exog, order=(0, 0, 0), seasonal_order=(1, 0, 0, 24), trend="c",
                        validate_specification=False)
        return model, original

    def fit(self, history):
        model, _ = self._model(history.tail(24 * 365))     # most recent year
        self.params = model.fit(disp=False, maxiter=60).params
        return self

    def predict(self, history):
        model, original = self._model(history)
        fitted = model.filter(self.params).predict()
        return fitted.reindex(original).to_numpy()


class Lstm:
    """Deep learning model that reads the previous 24 hours."""

    def __init__(self, features):
        self.features = features

    def _sequences(self, history):
        frame, original = hourly(history, self.features)
        values = (frame.ffill().bfill().to_numpy() - self.mean) / self.std
        padded = np.vstack([np.repeat(values[:1], LOOKBACK - 1, axis=0), values])
        windows = np.lib.stride_tricks.sliding_window_view(padded, LOOKBACK, axis=0)
        return windows.transpose(0, 2, 1).astype("float32"), frame.index, original

    def fit(self, train, y_train, validation, y_validation):
        import tensorflow as tf
        from models.lstm_model import build_lstm

        tf.keras.utils.set_random_seed(42)
        self.mean = train[self.features].mean().to_numpy()
        self.std = train[self.features].std().replace(0, 1).fillna(1).to_numpy()
        self.y_mean, self.y_std = float(np.mean(y_train)), float(np.std(y_train)) or 1.0

        def prepare(data, y):
            windows, index, original = self._sequences(data)
            rows = index.get_indexer(original)
            rows_ok = rows >= LOOKBACK - 1
            return windows[rows[rows_ok]], (np.asarray(y)[rows_ok] - self.y_mean) / self.y_std

        self.network = build_lstm(LOOKBACK, len(self.features))
        self.network.fit(
            *prepare(train, y_train), validation_data=prepare(validation, y_validation),
            epochs=20, batch_size=128, verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
        return self

    def predict(self, history):
        windows, index, original = self._sequences(history)
        values = self.network.predict(windows, batch_size=512, verbose=0).ravel()
        result = pd.Series(values * self.y_std + self.y_mean, index=index)
        result.iloc[:LOOKBACK - 1] = np.nan
        return result.reindex(original).to_numpy()


class Circular:
    """Wind direction: forecast sine and cosine separately, then combine."""

    def __init__(self, sin_model, cos_model):
        self.sin_model, self.cos_model = sin_model, cos_model

    def predict(self, history):
        angle = np.arctan2(self.sin_model.predict(history), self.cos_model.predict(history))
        return np.degrees(angle) % 360