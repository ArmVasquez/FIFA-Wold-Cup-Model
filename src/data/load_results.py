"""Load and clean the Kaggle historical results dataset (data/raw/results.csv).

Splits the cleaned data into:
- matches_historical.csv: played matches (has scores) -> training data for the model.
- matches_upcoming.csv: scheduled matches with no score yet (e.g. World Cup 2026
  fixtures still in progress) -> matches to predict / compare against odds.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "results.csv"
PROCESSED_DIR = ROOT / "data" / "processed"


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Some rows are duplicate entries of the same match under different city
    # spellings (e.g. "Gibraltar" vs "Europa Point"); same date/teams/score
    # collapses to one row. Rows that differ in score on the same date/teams
    # (e.g. two Tahiti vs New Caledonia friendlies on 1974-02-17) are kept —
    # same-day doubleheaders happen in these datasets.
    df = df.drop_duplicates(
        subset=["date", "home_team", "away_team", "home_score", "away_score"]
    )
    return df.sort_values("date").reset_index(drop=True)


def split_played_upcoming(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    played_mask = df["home_score"].notna() & df["away_score"].notna()

    played = df[played_mask].copy()
    played[["home_score", "away_score"]] = played[["home_score", "away_score"]].astype(int)

    upcoming = df[~played_mask].drop(columns=["home_score", "away_score"]).copy()

    return played, upcoming


def run(raw_path: Path = RAW_PATH, out_dir: Path = PROCESSED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    df = clean(load_raw(raw_path))
    played, upcoming = split_played_upcoming(df)

    played.to_csv(out_dir / "matches_historical.csv", index=False)
    upcoming.to_csv(out_dir / "matches_upcoming.csv", index=False)

    print(f"raw rows:              {len(df)}")
    print(f"historical (played):   {len(played)} -> matches_historical.csv")
    print(f"upcoming (unplayed):   {len(upcoming)} -> matches_upcoming.csv")


if __name__ == "__main__":
    run()
