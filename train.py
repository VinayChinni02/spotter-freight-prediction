"""Backtest the rate model and write both Spotter prediction files."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import RateModel, lane


def read(folder, name):
    for candidate in (name, name.replace("_", "-")):
        path = folder / candidate
        if path.is_file():
            frame = pd.read_csv(path)
            if "date" in frame:
                frame["date"] = pd.to_datetime(frame.date, errors="raise")
            return frame
    raise FileNotFoundError(folder / name)


def check_inputs(train, future, template):
    for frame in (train, future, template):
        if frame.load_id.isna().any() or not frame.load_id.is_unique:
            raise ValueError("Expected nonmissing, unique load IDs")
    if set(future.load_id) != set(template.load_id) or len(future) != 12000:
        raise ValueError("Final loads and template must cover the same 12,000 IDs")
    if set(train.load_id) & set(future.load_id) or train.date.max() >= future.date.min():
        raise ValueError("Final loads must be distinct and later than training")
    if not np.isfinite(train.posted_rate).all() or not train.posted_rate.gt(0).all():
        raise ValueError("Training prices must be positive and finite")
    for frame in (train, future):
        if not (frame.distance.gt(0) & np.isfinite(frame.distance)).all():
            raise ValueError("Mileage must be finite and positive")
        if not frame.equipment.isin(["Dry Van", "Reefer", "Flatbed"]).all():
            raise ValueError("Unexpected equipment type")
        if frame[["pickup", "delivery", "pickup_lat", "pickup_lon",
                  "delivery_lat", "delivery_lon", "date"]].isna().any().any():
            raise ValueError("Missing route or date")


def metrics(sample, name, frame, predictions):
    err = np.abs(frame.posted_rate.to_numpy() - predictions)
    pct = 100 * err / frame.posted_rate.to_numpy()
    return dict(sample=sample, model=name, n=len(frame), mae=err.mean(),
                rmse=np.sqrt(np.mean(err**2)), mape=pct.mean(),
                median_ape=np.median(pct), within_5=np.mean(pct <= 5) * 100,
                within_10=np.mean(pct <= 10) * 100,
                wape=100 * err.sum() / frame.posted_rate.sum())


def baseline(train, test):
    # Equipment-specific typical price per mile in fixed distance bands.
    def band(d):
        return np.searchsorted([250, 500, 750, 1000, 1500, 2000, 2500], d.distance)
    rpm = train.posted_rate / train.distance
    rates = rpm.groupby([train.equipment, band(train)]).median()
    idx = pd.MultiIndex.from_arrays([test.equipment, band(test)])
    return rates.reindex(idx).fillna(rpm.median()).to_numpy() * test.distance.to_numpy()


def backtest(train):
    results = []
    for end, name in [(4, "May-Jun"), (6, "Jul-Aug"), (8, "Sep-Oct")]:
        past = train[train.date.dt.month <= end]
        test = train[train.date.dt.month.between(end + 1, end + 2)]
        model = RateModel().fit(past)
        final = model.predict(test)
        for variant, pred in [
            ("Band median", baseline(past, test)),
            ("No lane adjustment", model.predict(test, adjust=False)),
            ("With quote", RateModel(use_quote=True).fit(past).predict(test)),
            ("Selected", final),
        ]:
            results.append(metrics(name, variant, test, pred))
        if end == 8:
            for kind, g in test.groupby("equipment"):
                results.append(metrics(kind, "Selected", g, model.predict(g)))
            # Simulate genuinely unseen cities without reusing their earlier loads.
            hidden = np.random.default_rng(42).choice(sorted(past.pickup.unique()), 8,
                                                       replace=False)
            def touches_hidden(frame):
                return frame.pickup.isin(hidden) | frame.delivery.isin(hidden)
            reduced = past[~touches_hidden(past)]
            cold = test[touches_hidden(test)]
            cold_model = RateModel().fit(reduced)
            results.append(metrics("Hidden cities", "Selected", cold, cold_model.predict(cold)))
            print("Held-out cities:", ", ".join(sorted(hidden)), "Training rows:", len(reduced))
    return pd.DataFrame(results)


def run(data, output):
    train = read(data, "train_test.csv")
    future = read(data, "validation.csv")
    template = read(data, "validation_predictions_template.csv")
    december = read(data, "december_chart_inputs.csv")
    check_inputs(train, future, template)
    print("Unseen directed lanes (loads):", (~lane(future).isin(lane(train))).sum())
    for label, frame in [("Train", train), ("Final", future)]:
        print(label, len(frame), "missing weight:", frame.weight.isna().sum(),
              "negative weight:", frame.weight.lt(0).sum(),
              "missing index:", frame.market_index.isna().sum())
    scores = backtest(train)
    print(scores.round(3).to_string(index=False))
    model = RateModel().fit(train)
    print("Pilot flags:", model.excluded, "Market shifts:", model.market.breaks.tolist())
    rates = pd.Series(model.predict(future), index=future.load_id)
    template["predicted_rate"] = template.load_id.map(rates)
    december["predicted_rate"] = model.predict(december)
    for frame in (template, december):
        if not (np.isfinite(frame.predicted_rate) & frame.predicted_rate.gt(0)).all():
            raise ValueError("Invalid price")
    (output / "data").mkdir(exist_ok=True, parents=True)
    scores.to_csv(output / "backtest.csv", index=False, float_format="%.6f")
    template.to_csv(output / "validation_predictions.csv", index=False, float_format="%.2f")
    december.date = december.date.dt.strftime("%Y-%m-%d")
    december.to_csv(output / "data/december_chart_inputs.csv", index=False, float_format="%.2f")
    # The diagnostic uses a fixed descriptive window only; fitting uses pilot residuals.
    rpm = train.posted_rate / train.distance
    middle = train[rpm.between(1.4, 3.8)]
    print("Monthly correlation of quote and RPM in the descriptive window:")
    for month, g in middle.groupby(middle.date.dt.month):
        print(month, round(g.quote_signal.corr(g.posted_rate / g.distance), 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data_dir, args.output_dir)
