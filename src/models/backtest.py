"""Backtest the Poisson model against a past World Cup: fit on data strictly
before the tournament started (no leakage), then evaluate the predicted
outcome probabilities against what actually happened.

Compares against two naive baselines: uniform (1/3 each) and the training
window's empirical home/draw/away frequency.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.poisson import DEFAULT_TRAINING_PATH, PoissonModel, fit

TOURNAMENTS = {
    "qatar_2022": {"start": "2022-11-20", "end": "2022-12-18"},
    "russia_2018": {"start": "2018-06-14", "end": "2018-07-15"},
}
OUTCOMES = ("home_win", "draw", "away_win")


def actual_outcome(row: pd.Series) -> str:
    if row["home_score"] > row["away_score"]:
        return "home_win"
    if row["home_score"] < row["away_score"]:
        return "away_win"
    return "draw"


def load_training_window(min_date: str, max_date: str, path: Path = DEFAULT_TRAINING_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[(df["date"] >= min_date) & (df["date"] < max_date)].copy()


def load_tournament_matches(
    start: str, end: str, tournament: str = "FIFA World Cup", path: Path = DEFAULT_TRAINING_PATH
) -> pd.DataFrame:
    df = pd.read_csv(path)
    mask = (df["tournament"] == tournament) & (df["date"] >= start) & (df["date"] <= end)
    return df[mask].copy()


def predict_matches(model: PoissonModel, matches: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in matches.iterrows():
        neutral = bool(row["neutral"]) if pd.notna(row["neutral"]) else True
        probs = model.match_probabilities(row["home_team"], row["away_team"], neutral=neutral)
        outcome = actual_outcome(row)
        predicted = max(OUTCOMES, key=lambda k: probs[k])
        records.append(
            {
                "date": row["date"],
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "score": f"{row['home_score']}-{row['away_score']}",
                "p_home": probs["home_win"],
                "p_draw": probs["draw"],
                "p_away": probs["away_win"],
                "actual": outcome,
                "predicted": predicted,
                "correct": predicted == outcome,
            }
        )
    return pd.DataFrame(records)


def score(predictions: pd.DataFrame) -> dict:
    actual_probs = predictions["actual"].apply(lambda o: OUTCOMES.index(o)).to_numpy()
    prob_matrix = predictions[["p_home", "p_draw", "p_away"]].to_numpy()
    one_hot = np.eye(3)[actual_probs]

    log_loss = -np.log(np.clip(prob_matrix[np.arange(len(predictions)), actual_probs], 1e-12, 1)).mean()
    brier = ((prob_matrix - one_hot) ** 2).sum(axis=1).mean()
    accuracy = predictions["correct"].mean()

    return {"accuracy": accuracy, "log_loss": log_loss, "brier": brier}


def baseline_scores(train_df: pd.DataFrame, matches: pd.DataFrame) -> dict:
    n = len(matches)
    actual = matches.apply(actual_outcome, axis=1)
    one_hot = pd.get_dummies(actual)[list(OUTCOMES)].to_numpy()

    uniform_probs = np.full((n, 3), 1 / 3)

    train_outcomes = train_df.apply(actual_outcome, axis=1)
    freq = train_outcomes.value_counts(normalize=True).reindex(OUTCOMES, fill_value=0).to_numpy()
    freq_probs = np.tile(freq, (n, 1))

    def scores_for(probs: np.ndarray) -> dict:
        idx = np.argmax(one_hot, axis=1)
        log_loss = -np.log(np.clip(probs[np.arange(n), idx], 1e-12, 1)).mean()
        brier = ((probs - one_hot) ** 2).sum(axis=1).mean()
        accuracy = (np.argmax(probs, axis=1) == idx).mean()
        return {"accuracy": accuracy, "log_loss": log_loss, "brier": brier}

    return {"uniform": scores_for(uniform_probs), "train_frequency": scores_for(freq_probs)}


def run(key: str = "qatar_2022", min_date: str = "2016-01-01") -> pd.DataFrame:
    cfg = TOURNAMENTS[key]
    train_df = load_training_window(min_date, cfg["start"])
    model = fit(train_df)

    matches = load_tournament_matches(cfg["start"], cfg["end"])
    predictions = predict_matches(model, matches)

    model_scores = score(predictions)
    baselines = baseline_scores(train_df, matches)

    out_path = DEFAULT_TRAINING_PATH.parent / f"backtest_{key}.csv"
    predictions.to_csv(out_path, index=False)

    print(f"backtest: {key} ({len(matches)} matches), trained on {len(train_df)} matches since {min_date}")
    print(f"{'model':<16} accuracy={model_scores['accuracy']:.3f}  log_loss={model_scores['log_loss']:.3f}  brier={model_scores['brier']:.3f}")
    for name, s in baselines.items():
        print(f"{name:<16} accuracy={s['accuracy']:.3f}  log_loss={s['log_loss']:.3f}  brier={s['brier']:.3f}")
    print(f"predictions saved to: {out_path}")

    return predictions


if __name__ == "__main__":
    run()
