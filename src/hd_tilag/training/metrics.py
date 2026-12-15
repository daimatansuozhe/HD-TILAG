from __future__ import annotations

import numpy as np


def classification_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    valid = mask.astype(bool) & np.isfinite(labels)
    if valid.sum() == 0:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    preds = (probabilities[valid] >= threshold).astype(int)
    y = labels[valid].astype(int)
    tp = float(((preds == 1) & (y == 1)).sum())
    tn = float(((preds == 0) & (y == 0)).sum())
    fp = float(((preds == 1) & (y == 0)).sum())
    fn = float(((preds == 0) & (y == 1)).sum())
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1.0)
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def portfolio_values(probabilities, opening, close, *, can_buy=None, can_sell=None):
    """Return initial capital and each session's marked value, net of execution fees."""
    scores, opens, closes = (np.asarray(x, dtype=float) for x in (probabilities, opening, close))
    if scores.ndim != 2 or not scores.size or scores.shape != opens.shape or scores.shape != closes.shape:
        raise ValueError("Expected matching, nonempty session-by-stock matrices")
    available = np.isfinite(opens) & (opens > 0)

    def allowed(flags):
        if flags is None:
            return available
        if np.shape(flags) != scores.shape:
            raise ValueError("Execution flags must match opening prices")
        return available & (np.asarray(flags) == 1)

    buys, sells = allowed(can_buy), allowed(can_sell)
    cash, fee = 1.0, 0.0003
    shares = np.zeros(scores.shape[1])
    marks = np.zeros_like(shares)
    values = [cash]
    for t, prob in enumerate(scores):
        sell = sells[t] & (prob < 0.5) & (shares > 0)
        cash += float(shares[sell] @ opens[t, sell]) * (1 - fee)
        shares[sell] = 0
        eligible = np.flatnonzero(buys[t] & np.isfinite(prob))
        if cash > 0 and eligible.size:
            top = eligible[np.argsort(-prob[eligible], kind="stable")[:10]]
            shares[top] += cash / len(top) / (1 + fee) / opens[t, top]
            cash = 0.0
        valid = np.isfinite(closes[t]) & (closes[t] > 0)
        marks = np.where(valid, closes[t], marks)
        if np.any((shares > 0) & (marks == 0)):
            raise ValueError("Missing closing valuation for a newly opened position")
        values.append(cash + float(shares @ marks))
    values[-1] = cash + float(shares @ marks) * (1 - fee)
    return np.asarray(values)


def backtest_metrics(probabilities, opening, close, *, risk_free_daily=None, **flags):
    values = portfolio_values(probabilities, opening, close, **flags)
    daily = np.diff(values) / values[:-1]
    volatility = daily.std(ddof=1) if len(daily) > 1 else 0
    sharpe = None
    if risk_free_daily is not None and volatility > 0:
        sharpe = float((np.mean(daily - np.asarray(risk_free_daily))) / volatility * np.sqrt(252))
    return {
        "cumulative_return": float(values[-1] - 1),
        "annualized_return": float(values[-1] ** (252 / len(daily)) - 1),
        "sharpe_ratio": sharpe,
        "max_drawdown": float(np.max(1 - values / np.maximum.accumulate(values))),
    }


def daily_risk_free(settings, dates):
    """Convert the most recent preceding DTB3 yield (percent p.a.) to a daily decimal."""
    if not settings.get("dtb3_csv"):
        return settings.get("risk_free_daily")
    import pandas as pd

    frame = pd.read_csv(settings["dtb3_csv"], na_values=["."])
    yields = pd.Series(pd.to_numeric(frame["DTB3"]).to_numpy(),
                       index=pd.to_datetime(frame.iloc[:, 0])).dropna().sort_index()
    aligned = pd.merge_asof(
        pd.DataFrame({"date": pd.to_datetime(dates)}),
        yields.rename_axis("date").rename("rate").reset_index(),
        on="date", direction="backward", allow_exact_matches=False,
    )
    if aligned["rate"].isna().any():
        raise ValueError("Include DTB3 observations before the evaluation window")
    return aligned["rate"].to_numpy() / 100 / 252
