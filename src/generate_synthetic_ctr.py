import argparse
import numpy as np
import pandas as pd
from pathlib import Path


DEVICES = ["mobile", "desktop", "tablet"]
OSES = ["android", "ios", "windows", "macos"]
COUNTRIES = ["TW", "JP", "US", "SG", "ID"]
SLOTS = ["banner", "native", "video"]


def simulate_ctr_row(rng):
    ad_id = rng.integers(1, 2000)
    campaign_id = rng.integers(1, 200)
    user_id = rng.integers(1, 100000)

    device = rng.choice(DEVICES, p=[0.7, 0.2, 0.1])
    os = rng.choice(OSES, p=[0.45, 0.35, 0.1, 0.1])
    country = rng.choice(COUNTRIES, p=[0.35, 0.25, 0.15, 0.15, 0.1])
    slot = rng.choice(SLOTS, p=[0.6, 0.25, 0.15])

    hour = rng.integers(0, 24)
    bid_price = np.round(rng.uniform(0.01, 3.0), 3)
    floor_price = np.round(rng.uniform(0.01, 1.5), 3)
    position = rng.integers(1, 6)

    base_logit = -3.0  # ~5% base CTR

    if device == "mobile":
        base_logit += 0.3
    if os == "ios":
        base_logit += 0.4
    if country in ["TW", "JP"]:
        base_logit += 0.2
    if 19 <= hour <= 23 or 7 <= hour <= 9:
        base_logit += 0.3
    if slot == "video":
        base_logit += 0.5
    if slot == "native":
        base_logit += 0.2

    base_logit += 0.15 * (bid_price - floor_price)
    base_logit += -0.15 * (position - 1)

    noise = rng.normal(0, 0.7)
    logit = base_logit + noise
    prob = 1.0 / (1.0 + np.exp(-logit))

    clicked = rng.binomial(1, prob)

    return {
        "ad_id": ad_id,
        "campaign_id": campaign_id,
        "user_id": user_id,
        "device": device,
        "os": os,
        "country": country,
        "slot": slot,
        "hour": hour,
        "bid_price": bid_price,
        "floor_price": floor_price,
        "position": position,
        "clicked": clicked,
        "click_proba_latent": prob,
    }


def generate_dataset(n_rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [simulate_ctr_row(rng) for _ in range(n_rows)]
    df = pd.DataFrame(rows)
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic CTR logs")
    parser.add_argument("--out", type=str, default="data/ctr_logs.csv")
    parser.add_argument("--rows", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate_dataset(args.rows, seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved synthetic CTR logs to {out_path} with shape {df.shape}")


if __name__ == "__main__":
    main()
