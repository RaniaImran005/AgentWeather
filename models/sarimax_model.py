
import numpy as np
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX


class WeatherSARIMAX:

    def __init__(self, order=(1, 0, 1)):
        self.order = order
        self.scaler = StandardScaler()
        self.model = None
        self.feature_columns = None

    def fit(self, X_train, y_train):
        self.feature_columns = list(X_train.columns)

        X_scaled = self.scaler.fit_transform(X_train)

        self.model = SARIMAX(
            endog=y_train,
            exog=X_scaled,
            order=self.order,
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        self.results = self.model.fit(
    method="lbfgs",
    maxiter=200,
    disp=False
)

        return self

    def predict(self, X):
        X_scaled = self.scaler.transform(
            X[self.feature_columns]
        )

        forecast = self.results.get_forecast(
            steps=len(X),
            exog=X_scaled
        )

        return np.asarray(forecast.predicted_mean)
