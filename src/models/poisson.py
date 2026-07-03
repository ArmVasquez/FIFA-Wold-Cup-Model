"""Baseline Poisson model for national team attack/defense ratings (Maher 1982
style): each team gets an attack and a defense rating, fit by maximum
likelihood so that

    home_goals ~ Poisson(lambda_home)
    away_goals ~ Poisson(lambda_away)

    lambda_home = exp(attack[home] - defense[away] + home_advantage)
    lambda_away = exp(attack[away] - defense[home])

home_advantage is only applied when the match isn't at a neutral venue. Goals
for the two sides are modeled as independent Poisson draws given the teams'
ratings (not a true bivariate Poisson with a shared covariance term) -- this
is the standard baseline before the Dixon-Coles low-score correction.

One team's attack/defense is fixed at 0 as the identifiability reference;
every other team's ratings are relative to it.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"

DEFAULT_TRAINING_PATH = PROCESSED_DIR / "matches_unified.csv"
DEFAULT_MIN_DATE = "2016-01-01"


@dataclass
class PoissonModel:
    teams: list[str]
    attack: dict[str, float]
    defense: dict[str, float]
    home_advantage: float
    reference_team: str

    def expected_goals(self, home_team: str, away_team: str, neutral: bool = True) -> tuple[float, float]:
        missing = [t for t in (home_team, away_team) if t not in self.attack]
        if missing:
            raise ValueError(f"team(s) not in training data, can't predict: {missing}")
        adv = 0.0 if neutral else self.home_advantage
        lam_home = np.exp(self.attack[home_team] - self.defense[away_team] + adv)
        lam_away = np.exp(self.attack[away_team] - self.defense[home_team])
        return lam_home, lam_away

    def match_probabilities(
        self, home_team: str, away_team: str, neutral: bool = True, max_goals: int = 15
    ) -> dict:
        lam_home, lam_away = self.expected_goals(home_team, away_team, neutral)
        home_pmf = poisson.pmf(np.arange(max_goals + 1), lam_home)
        away_pmf = poisson.pmf(np.arange(max_goals + 1), lam_away)
        score_matrix = np.outer(home_pmf, away_pmf)

        return {
            "lambda_home": lam_home,
            "lambda_away": lam_away,
            "home_win": np.tril(score_matrix, -1).sum(),
            "draw": np.trace(score_matrix),
            "away_win": np.triu(score_matrix, 1).sum(),
            "score_matrix": score_matrix,
        }

    def rating_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"team": self.teams, "attack": [self.attack[t] for t in self.teams], "defense": [self.defense[t] for t in self.teams]}
        ).sort_values("attack", ascending=False).reset_index(drop=True)


def load_training_data(min_date: str = DEFAULT_MIN_DATE, path: Path = DEFAULT_TRAINING_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[df["date"] >= min_date].copy()


def fit(df: pd.DataFrame, reference_team: str | None = None) -> PoissonModel:
    teams = sorted(set(df["home_team"]) | set(df["away_team"]))
    n_teams = len(teams)
    if reference_team is None:
        reference_team = teams[0]
    team_to_pos = {t: i for i, t in enumerate(teams)}
    ref_pos = team_to_pos[reference_team]
    n_free = n_teams - 1  # attack/defense params, excluding the fixed reference team

    home_pos = df["home_team"].map(team_to_pos).to_numpy()
    away_pos = df["away_team"].map(team_to_pos).to_numpy()
    home_goals = df["home_score"].to_numpy(dtype=float)
    away_goals = df["away_score"].to_numpy(dtype=float)
    # football-data.org rows carry a `neutral` flag derived from host-country
    # membership (see fetch_football_data.HOST_COUNTRIES); any other source
    # that omits it defaults to neutral=True, the common case for internationals.
    neutral = df["neutral"].fillna(True).astype(bool).to_numpy()

    def unpack(params: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        attack = np.insert(params[:n_free], ref_pos, 0.0)
        defense = np.insert(params[n_free : 2 * n_free], ref_pos, 0.0)
        home_adv = params[-1]
        return attack, defense, home_adv

    def neg_log_likelihood_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        attack, defense, home_adv = unpack(params)
        adv = np.where(neutral, 0.0, home_adv)
        lam_home = np.exp(attack[home_pos] - defense[away_pos] + adv)
        lam_away = np.exp(attack[away_pos] - defense[home_pos])
        log_lik = (
            home_goals * np.log(lam_home) - lam_home + away_goals * np.log(lam_away) - lam_away
        )

        home_resid = home_goals - lam_home
        away_resid = away_goals - lam_away

        attack_grad = np.zeros(n_teams)
        defense_grad = np.zeros(n_teams)
        np.add.at(attack_grad, home_pos, home_resid)
        np.add.at(attack_grad, away_pos, away_resid)
        np.add.at(defense_grad, away_pos, -home_resid)
        np.add.at(defense_grad, home_pos, -away_resid)
        home_adv_grad = (home_resid * ~neutral).sum()

        grad = np.concatenate(
            [
                np.delete(attack_grad, ref_pos),
                np.delete(defense_grad, ref_pos),
                [home_adv_grad],
            ]
        )
        return -log_lik.sum(), -grad

    x0 = np.zeros(2 * n_free + 1)
    x0[-1] = 0.3  # starting guess for home advantage, refined by the optimizer

    result = minimize(neg_log_likelihood_and_grad, x0, method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(f"model fit did not converge: {result.message}")

    attack, defense, home_adv = unpack(result.x)
    return PoissonModel(
        teams=teams,
        attack=dict(zip(teams, attack)),
        defense=dict(zip(teams, defense)),
        home_advantage=float(home_adv),
        reference_team=reference_team,
    )


if __name__ == "__main__":
    training_df = load_training_data()
    model = fit(training_df)

    print(f"trained on {len(training_df)} matches since {DEFAULT_MIN_DATE}, {len(model.teams)} teams")
    print(f"reference team: {model.reference_team}")
    print(f"home advantage (log-goals): {model.home_advantage:.3f}")
    print()
    print("top 10 attack ratings:")
    print(model.rating_table().head(10).to_string(index=False))
