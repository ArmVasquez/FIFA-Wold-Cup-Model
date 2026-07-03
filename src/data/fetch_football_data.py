"""Fetch current/recent World Cup match data from the football-data.org API.

Free-tier docs: https://www.football-data.org/documentation/quickstart
Saves the raw API response (source of truth) to data/raw/, and a flattened,
easy-to-read CSV to data/processed/. Reconciling team names against the
Kaggle dataset happens later, as a separate unification step.
"""

import json
import os
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT / ".env"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

BASE_URL = "https://api.football-data.org/v4"
COMPETITION = "WC"  # FIFA World Cup


def get_api_key() -> str:
    load_dotenv(ENV_PATH)
    key = os.environ.get("FOOTBALL_DATA_API_KEY")
    if not key:
        raise RuntimeError(f"FOOTBALL_DATA_API_KEY not set in {ENV_PATH}")
    return key


def fetch_matches(competition: str = COMPETITION) -> dict:
    resp = requests.get(
        f"{BASE_URL}/competitions/{competition}/matches",
        headers={"X-Auth-Token": get_api_key()},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def save_raw_json(data: dict, out_dir: Path = RAW_DIR, filename: str = "football_data_wc_matches.json") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return out_path


def matches_to_dataframe(data: dict) -> pd.DataFrame:
    rows = []
    for m in data["matches"]:
        full_time = m["score"]["fullTime"]
        rows.append(
            {
                "date": m["utcDate"][:10],
                "home_team": m["homeTeam"]["name"],
                "away_team": m["awayTeam"]["name"],
                "home_score": full_time["home"],
                "away_score": full_time["away"],
                "status": m["status"],
                "stage": m["stage"],
                "group": m["group"],
                "matchday": m["matchday"],
                "tournament": data["competition"]["name"],
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values("date").reset_index(drop=True)


def run(competition: str = COMPETITION, out_filename: str = "matches_api_wc2026.csv") -> None:
    data = fetch_matches(competition)
    raw_path = save_raw_json(data)

    df = matches_to_dataframe(data)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / out_filename
    df.to_csv(out_path, index=False)

    print(f"matches fetched:        {len(df)}")
    print(f"status breakdown:       {df['status'].value_counts().to_dict()}")
    print(f"raw JSON saved to:      {raw_path}")
    print(f"flattened CSV saved to: {out_path}")


if __name__ == "__main__":
    run()
