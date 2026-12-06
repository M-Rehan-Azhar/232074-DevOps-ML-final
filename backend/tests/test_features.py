import pandas as pd

from virality_model import MODEL_FEATURES, prepare_features


def test_feature_preparation(payload):
    raw = dict(payload, sentiment_negative=-0.1, sentiment_positive=0.6, sentiment_neutral=0.5,
               day_of_week=6)
    out = prepare_features(pd.DataFrame([raw]))
    row = out.iloc[0]
    assert list(out.columns) == MODEL_FEATURES
    assert row["sentiment_negative"] == 0.0                      # clipped
    assert abs(row[["sentiment_positive", "sentiment_neutral", "sentiment_negative"]].sum() - 1) < 1e-9
    assert row["is_weekend"] == 1.0                               # derived from Sunday
    assert row["day_of_week"] == "6"                              # categorical as string
    assert row["follower_growth_rate"] == raw["followers"] / (raw["account_age_days"] + 1)
