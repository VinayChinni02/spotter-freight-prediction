"""Small self-contained tests. No assessment data required."""
import unittest

import numpy as np
import pandas as pd

from model import RateModel
from score import DECEMBER_DATES, validate_december, validate_predictions


class Checks(unittest.TestCase):
    def test_bad_predictions(self):
        df = pd.DataFrame({"load_id": [f"TE-{i:06d}" for i in range(1, 12001)],
                           "predicted_rate": 1250.0})
        validate_predictions(df)
        for invalid in (0.0, -1.0, np.inf, np.nan):
            df.loc[0, "predicted_rate"] = invalid
            with self.assertRaises(SystemExit):
                validate_predictions(df)
        df.loc[0, "predicted_rate"] = 1000
        df.loc[0, "load_id"] = df.loc[1, "load_id"]
        with self.assertRaises(SystemExit):
            validate_predictions(df)

    def test_chart(self):
        df = pd.DataFrame(dict(pickup="Lexington", delivery="Fort Wayne", distance=360,
                               equipment="Dry Van", weight=32000, date=DECEMBER_DATES,
                               predicted_rate=800))
        validate_december(df)
        df.loc[0, "distance"] = 362
        with self.assertRaises(SystemExit):
            validate_december(df)

    def test_predictions(self):
        rng = np.random.default_rng(0)
        n = 500
        train = pd.DataFrame(dict(
            date=pd.date_range("2025-01-01", periods=n, freq="6h"),
            pickup="A", delivery="B", pickup_lat=36., pickup_lon=-92.,
            delivery_lat=38., delivery_lon=-90., distance=rng.uniform(100, 1200, n),
            equipment="Dry Van", weight=rng.uniform(5000, 47000, n),
            market_index=rng.normal(1, .02, n)))
        train["posted_rate"] = 100 + 2 * train.distance
        train.loc[0, "posted_rate"] *= 5
        model = RateModel().fit(train)
        self.assertGreaterEqual(model.excluded, 1)
        test = train.iloc[:3].drop(columns="posted_rate").copy()
        test.loc[0, "pickup"] = "New city"
        test.loc[1, "weight"] = np.nan
        test.loc[2, "market_index"] = np.nan
        p = model.predict(test)
        self.assertTrue(np.isfinite(p).all() and (p > 0).all())
        np.testing.assert_allclose(p, model.predict(test.assign(weight=-test.weight,
                                                               quote_signal=999)))
        np.testing.assert_allclose(p, model.predict(test.iloc[::-1])[::-1])
        # The compact chart schema lacks both coordinates and an index.
        compact = test.iloc[1:][["pickup", "delivery", "distance", "equipment", "weight", "date"]]
        self.assertTrue(np.isfinite(model.predict(compact)).all())


if __name__ == "__main__":
    unittest.main()
