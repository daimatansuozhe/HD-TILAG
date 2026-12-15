import numpy as np

from hd_tilag.training.metrics import backtest_metrics, classification_metrics


def test_classification_metrics_respect_mask():
    probs = np.array([[0.8, 0.2, 0.9]])
    labels = np.array([[1.0, 0.0, 0.0]])
    mask = np.array([[1.0, 1.0, 0.0]])

    metrics = classification_metrics(probs, labels, mask)

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_cash_fees_and_first_day_drawdown():
    result = backtest_metrics([[0.4]], [[100]], [[90]])
    expected = 0.9 * 0.9997 / 1.0003
    assert np.isclose(result["cumulative_return"], expected - 1)
    assert np.isclose(result["max_drawdown"], 1 - expected)
    assert result["sharpe_ratio"] is None


def test_rank_change_does_not_sell_and_sale_proceeds_top_up():
    from hd_tilag.training.metrics import portfolio_values

    prices = np.ones((3, 11))
    scores = np.full_like(prices, 0.8)
    scores[0, -1] = 0.1
    scores[1:, 0] = 0.6
    scores[2, 0] = 0.1
    prices[1:, 0] = 2
    close = prices.copy()
    close[2, 1] = 2
    nav = portfolio_values(scores, prices, close)
    assert np.isclose(nav[2], 1.1 / 1.0003)
    assert np.isclose(nav[3], (1 + 0.2 * 0.9997 / 1.0003 * 1.1) * 0.9997 / 1.0003)


def test_suspension_and_blocked_trade():
    from hd_tilag.training.metrics import portfolio_values

    nav = portfolio_values([[0.9], [0.2], [0.1]], [[10], [np.nan], [20]],
                           [[12], [np.nan], [15]], can_sell=[[1], [1], [0]])
    assert nav[2] == nav[1]
    assert np.isclose(nav[3], 1.5 * 0.9997 / 1.0003)
    assert backtest_metrics([[0.9]], [[1]], [[3]], can_buy=[[0]])["cumulative_return"] == 0


def test_dtb3_uses_previous_observation(tmp_path):
    from hd_tilag.training.metrics import daily_risk_free

    path = tmp_path / "dtb3.csv"
    path.write_text("DATE,DTB3\n2020-01-03,2.52\n2020-01-06,5.04\n")
    rates = daily_risk_free({"dtb3_csv": path}, ["2020-01-06", "2020-01-07"])
    np.testing.assert_allclose(rates, [0.0001, 0.0002])
