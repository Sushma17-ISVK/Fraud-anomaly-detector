"""Flag suspicious gift-card transactions in synthetic data."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(42)


def make_data(n_normal=2000, n_fraud=60):
    def block(n, amount, per_day, age, is_fraud):
        return pd.DataFrame({
            "amount": rng.gamma(4, amount / 4, n).round(2),
            "cards_used_24h": 1 + rng.poisson(per_day, n),
            "account_age_days": rng.integers(*age, n),
            "is_fraud": is_fraud,
        })

    df = pd.concat([
        block(n_normal, 40, 0.3, (30, 2000), 0),
        block(n_fraud, 220, 5, (0, 30), 1),
    ])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.insert(0, "transaction_id", range(1, len(df) + 1))
    return df


def score(df):
    features = df[["amount", "cards_used_24h", "account_age_days"]]
    model = IsolationForest(n_estimators=200, random_state=42).fit(features)
    anomaly = -model.score_samples(features)
    # Priority weighs how unusual a transaction is by the money at stake
    df["priority"] = (anomaly * np.log1p(df["amount"])).round(3)
    return df.sort_values("priority", ascending=False)


if __name__ == "__main__":
    ranked = score(make_data())
    ranked.to_csv("ranked_alerts.csv", index=False)
    top = ranked.head(50)
    print(top.head(10).to_string(index=False))
    print(f"\nPrecision in top 50: {top.is_fraud.mean():.0%}")
    print(f"Recall in top 50: {top.is_fraud.sum() / ranked.is_fraud.sum():.0%}")
