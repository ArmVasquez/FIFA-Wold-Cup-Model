"""Compare the Poisson model's outcome probabilities against Draftea's
decimal odds to find value bets.

Odds are entered manually into `data/raw/odds_draftea.csv` (no Draftea API/
scraper exists) with columns `date,home_team,away_team,odds_home,odds_draw,
odds_away`. Team names must match the Kaggle naming convention used by
`matches_unified.csv`/`fixtures_unified.csv` (see `unify.TEAM_NAME_ALIASES`)
-- not necessarily what Draftea displays.

Implied probability is `1/odds` per outcome, then normalized so the three
sum to 1 -- this removes the bookmaker's overround (vig) rather than
comparing the model against odds that are deliberately skewed to guarantee
a house margin.
"""

from pathlib import Path

import pandas as pd

from src.models.poisson import DEFAULT_MIN_DATE, PoissonModel, fit, load_training_data

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

DEFAULT_ODDS_PATH = RAW_DIR / "odds_draftea.csv"
DEFAULT_FIXTURES_PATH = PROCESSED_DIR / "fixtures_unified.csv"

OUTCOMES = ("home", "draw", "away")


def implied_probabilities(odds_home: float, odds_draw: float, odds_away: float) -> dict:
    raw = {"home": 1 / odds_home, "draw": 1 / odds_draw, "away": 1 / odds_away}
    overround = sum(raw.values()) - 1
    total = sum(raw.values())
    return {
        "p_home": raw["home"] / total,
        "p_draw": raw["draw"] / total,
        "p_away": raw["away"] / total,
        "overround": overround,
    }


def load_odds(path: Path = DEFAULT_ODDS_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def find_value_bets(
    model: PoissonModel,
    odds_df: pd.DataFrame,
    fixtures_path: Path = DEFAULT_FIXTURES_PATH,
) -> pd.DataFrame:
    fixtures = pd.read_csv(fixtures_path)[["date", "home_team", "away_team", "neutral"]]
    merged = odds_df.merge(fixtures, on=["date", "home_team", "away_team"], how="left")

    missing = merged[merged["neutral"].isna()]
    if not missing.empty:
        rows = list(missing[["date", "home_team", "away_team"]].itertuples(index=False, name=None))
        raise ValueError(
            f"odds row(s) not found in fixtures_unified.csv (check date/team names): {rows}"
        )

    records = []
    for _, row in merged.iterrows():
        neutral = bool(row["neutral"])
        model_probs = model.match_probabilities(row["home_team"], row["away_team"], neutral=neutral)
        implied = implied_probabilities(row["odds_home"], row["odds_draw"], row["odds_away"])

        record = {
            "date": row["date"],
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "overround": implied["overround"],
        }
        for outcome, model_key, odds_col in (
            ("home", "home_win", "odds_home"),
            ("draw", "draw", "odds_draw"),
            ("away", "away_win", "odds_away"),
        ):
            model_p = model_probs[model_key]
            implied_p = implied[f"p_{outcome}"]
            record[f"odds_{outcome}"] = row[odds_col]
            record[f"model_p_{outcome}"] = model_p
            record[f"implied_p_{outcome}"] = implied_p
            record[f"edge_{outcome}"] = model_p - implied_p

        edges = {o: record[f"edge_{o}"] for o in OUTCOMES}
        best_outcome = max(edges, key=edges.get)
        record["best_bet"] = best_outcome if edges[best_outcome] > 0 else None
        record["best_edge"] = edges[best_outcome]
        records.append(record)

    return pd.DataFrame(records)


def run(odds_path: Path = DEFAULT_ODDS_PATH) -> pd.DataFrame:
    training_df = load_training_data()
    model = fit(training_df)

    odds_df = load_odds(odds_path)
    value_bets = find_value_bets(model, odds_df)

    out_path = PROCESSED_DIR / "value_bets.csv"
    value_bets.to_csv(out_path, index=False)

    print(f"trained on {len(training_df)} matches since {DEFAULT_MIN_DATE}")
    print(f"checked {len(value_bets)} match(es) from {odds_path.name}\n")

    found = value_bets[value_bets["best_bet"].notna()]
    if found.empty:
        print("no value bets found (model never beats the implied probability).")
    else:
        for _, r in found.iterrows():
            model_p = r[f"model_p_{r['best_bet']}"]
            implied_p = r[f"implied_p_{r['best_bet']}"]
            print(
                f"{r['date']}  {r['home_team']} vs {r['away_team']}  "
                f"-> bet {r['best_bet']} (edge {r['best_edge']:+.3f}, "
                f"model {model_p:.3f} vs implied {implied_p:.3f})"
            )
    print(f"\nfull comparison saved to: {out_path}")

    return value_bets


if __name__ == "__main__":
    run()
