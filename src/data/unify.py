"""Unify the Kaggle historical dataset with football-data.org API data into one
consistent match dataset.

Strategy: Kaggle is the long-run historical base. For the date range the API
covers (the current tracked competition/season), the API is authoritative --
it's the live, continuously-updated source -- so the overlapping Kaggle rows
in that range are dropped in favor of the API's version.

Requires matches_historical.csv / matches_upcoming.csv (src/data/load_results.py)
and matches_api_wc2026.csv (src/data/fetch_football_data.py) to already exist
in data/processed/.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"

# football-data.org team names -> Kaggle-canonical team names. These aren't
# renamed countries (former_names.csv doesn't apply) -- just naming/spelling
# variants between the two sources, found by diffing team name sets.
TEAM_NAME_ALIASES = {
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Cape Verde Islands": "Cape Verde",
    "Congo DR": "DR Congo",
    "Czechia": "Czech Republic",
}


def load_kaggle() -> tuple[pd.DataFrame, pd.DataFrame]:
    played = pd.read_csv(PROCESSED_DIR / "matches_historical.csv")
    played["source"] = "kaggle"

    upcoming = pd.read_csv(PROCESSED_DIR / "matches_upcoming.csv")
    upcoming["source"] = "kaggle"

    return played, upcoming


def load_api(filename: str = "matches_api_wc2026.csv") -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / filename)
    df["source"] = "football-data.org"
    df["home_team"] = df["home_team"].replace(TEAM_NAME_ALIASES)
    df["away_team"] = df["away_team"].replace(TEAM_NAME_ALIASES)
    return df


def unify(
    kaggle_played: pd.DataFrame, kaggle_upcoming: pd.DataFrame, api_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    api_start = api_df["date"].min()
    kaggle_played = kaggle_played[kaggle_played["date"] < api_start]
    kaggle_upcoming = kaggle_upcoming[kaggle_upcoming["date"] < api_start]

    api_played = api_df[api_df["status"] == "FINISHED"].copy()
    api_played[["home_score", "away_score"]] = api_played[["home_score", "away_score"]].astype(int)

    # Anything not FINISHED (SCHEDULED/TIMED/LIVE/...) isn't a final result yet,
    # including the in-progress match -- its score is partial, not usable for training.
    api_unplayed = api_df[api_df["status"] != "FINISHED"].copy()

    played = pd.concat([kaggle_played, api_played], ignore_index=True, sort=False)
    played = played.sort_values("date").reset_index(drop=True)

    upcoming = pd.concat([kaggle_upcoming, api_unplayed], ignore_index=True, sort=False)
    upcoming = upcoming.sort_values("date").reset_index(drop=True)

    return played, upcoming


def run() -> None:
    kaggle_played, kaggle_upcoming = load_kaggle()
    api_df = load_api()
    played, upcoming = unify(kaggle_played, kaggle_upcoming, api_df)

    played.to_csv(PROCESSED_DIR / "matches_unified.csv", index=False)
    upcoming.to_csv(PROCESSED_DIR / "fixtures_unified.csv", index=False)

    print(f"unified played matches: {len(played)} -> matches_unified.csv")
    print(f"  by source: {played['source'].value_counts().to_dict()}")
    print(f"unified upcoming/TBD:   {len(upcoming)} -> fixtures_unified.csv")
    print(f"  by status: {upcoming['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    run()
