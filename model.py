"""Estimate log dollars per mile, then scale by the quoted miles."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer


def lane(frame):
    return frame.pickup + " -> " + frame.delivery


def calendar(date):
    day = date.dt.dayofyear.to_numpy()
    return np.column_stack([f(day * 2 * np.pi / period)
                            for period in (365.25, 7) for f in (np.sin, np.cos)])


class Market:
    """Learn the smooth index and persistent shifts from past dates alone."""

    def fit(self, frame):
        daily = frame.groupby("date").market_index.mean().sort_index()
        # Compare the same weekday. A step produces a run of large differences.
        changed = daily.diff(7).abs().gt(0.07)
        self.breaks = daily.index[changed & ~changed.shift(fill_value=False)]
        usable = daily.dropna()
        self.curve = Ridge(alpha=0.001).fit(
            self.features(usable.index.to_series()), usable.to_numpy())
        return self

    def steps(self, date):
        return np.column_stack([(date >= day).astype(float) for day in self.breaks]
                               or [np.zeros(len(date))])

    def features(self, date):
        return np.column_stack([calendar(date), self.steps(date)])

    def shift(self, frame):
        # Difference from a smooth, no-shift market. Observed indices can
        # reflect a new level even before we have rates from that period.
        smooth = self.curve.intercept_ + calendar(frame.date) @ self.curve.coef_[:4]
        return self.values(frame) - smooth

    def values(self, frame):
        typical = self.curve.predict(self.features(frame.date))
        if "market_index" not in frame:
            return typical
        return np.where(frame.market_index.isna(), typical, frame.market_index)


class RateModel:
    def __init__(self, use_quote=False):
        self.use_quote = use_quote

    def features(self, frame):
        miles = np.log(frame.distance.to_numpy() / 1000)
        weight = frame.weight.abs().replace(0, np.nan).fillna(self.median_weight)
        distance_curve = self.distance.transform(miles[:, None])
        weight_curve = self.weight.transform(weight.to_numpy()[:, None])
        # A smooth coordinate surface works even if a city has no rate history.
        coords = frame[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]]
        scaled = (coords.to_numpy() - [36, -93, 36, -93]) / [8, 22, 8, 22]
        geography = self.geo.transform(scaled)
        date = frame.date
        days_left = (date + pd.offsets.QuarterEnd(0) - date).dt.days.to_numpy()
        ramp = np.maximum(0, 1 - days_left[:, None] / np.arange(10, 61, 10))
        base = np.column_stack([np.ones(len(frame)), distance_curve, weight_curve, ramp])
        blocks = [base, geography]
        for kind in ("Flatbed", "Reefer"):
            blocks.append(base * frame.equipment.eq(kind).to_numpy()[:, None])
        market = self.market.values(frame) - 1
        blocks.extend([date.dt.dayofyear / 365, self.market.shift(frame),
                       market, market * miles, market * miles**2])
        if self.use_quote:
            blocks.append(frame.quote_signal)
        return np.column_stack(blocks)

    def fit(self, train):
        self.market = Market().fit(train)
        weight = train.weight.abs().replace(0, np.nan)
        self.median_weight = weight.median()
        self.weight = SplineTransformer(n_knots=9, include_bias=False).fit(
            weight.fillna(self.median_weight).to_numpy()[:, None])
        self.distance = SplineTransformer(n_knots=14, include_bias=False).fit(
            np.log(train.distance.to_numpy()[:, None] / 1000))
        self.geo = PolynomialFeatures(4, include_bias=False).fit(np.zeros((1, 4)))
        for role in ("pickup", "delivery"):
            cols = [role + "_lat", role + "_lon"]
            setattr(self, role, train.groupby(role)[cols].median())
        x = self.features(train)
        y = np.log(train.posted_rate.to_numpy() / train.distance.to_numpy())
        # One pilot fit detects gross multiplicative label errors. Every evaluation
        # load is retained, regardless of its observed price.
        pilot = Ridge(alpha=1).fit(x, y)
        keep = np.abs(y - pilot.predict(x)) < np.log(1.5)
        self.excluded = int((~keep).sum())
        self.regression = Ridge(alpha=0.05).fit(x[keep], y[keep])
        error = pd.Series(y[keep] - self.regression.predict(x[keep]), index=train.index[keep])
        grouped = error.groupby(lane(train.loc[keep]))
        # Two zero-residual pseudo-observations temper thin lane histories.
        self.adjustment = grouped.sum() / (grouped.size() + 2)
        return self

    def predict(self, frame, adjust=True):
        frame = frame.copy()
        for role in ("pickup", "delivery"):
            if role + "_lat" not in frame:
                frame = frame.join(getattr(self, role), on=role)
        estimate = self.regression.predict(self.features(frame))
        if adjust:
            estimate += lane(frame).map(self.adjustment).fillna(0).to_numpy()
        return np.exp(estimate) * frame.distance.to_numpy()
