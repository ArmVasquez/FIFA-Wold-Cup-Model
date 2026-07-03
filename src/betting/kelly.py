"""Fractional Kelly stake sizing for a value bet identified by `odds.py`.

Full Kelly (`fraction=1.0`) maximizes long-run bankroll growth but is highly
volatile and punishing when the model's edge is wrong or overstated.
Fractional Kelly (commonly 0.25-0.5) trades some growth for a much smaller
risk of large drawdowns -- appropriate here since the model's probabilities
are estimates, not certainties.
"""


def kelly_stake(model_prob: float, decimal_odds: float, fraction: float = 0.25) -> float:
    """Fraction of bankroll to stake, in [0, 1]. 0 means no bet (no edge)."""
    b = decimal_odds - 1  # net odds
    full_kelly = (b * model_prob - (1 - model_prob)) / b
    return max(0.0, fraction * full_kelly)
