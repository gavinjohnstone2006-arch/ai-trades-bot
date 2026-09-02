"""Sanity tests for the Mise forecasting engine. Run with: python3 -m pytest tests/
or directly: python3 tests/test_forecasting.py"""

import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mise.forecasting import DailySales, backtest_accuracy, forecast_sales


def _synthetic_history(start: date, days: int) -> list[DailySales]:
    """Weekday-shaped fake sales: weekends high, Mondays low, no noise."""
    weekday_level = {0: 3000.0, 1: 3200.0, 2: 3400.0, 3: 3800.0, 4: 5200.0, 5: 5800.0, 6: 4500.0}
    return [
        DailySales(day=start + timedelta(days=i), net_sales=weekday_level[(start + timedelta(days=i)).weekday()])
        for i in range(days)
    ]


def test_forecast_matches_clean_weekday_pattern():
    history = _synthetic_history(date(2026, 1, 5), 84)  # 12 weeks from a Monday
    target = date(2026, 3, 30)  # the following Monday
    [result] = forecast_sales(history, [target])
    assert result.forecasted_sales == 3000.0, result
    assert "Monday" in result.basis


def test_bias_and_event_multiplier_apply():
    history = _synthetic_history(date(2026, 1, 5), 84)
    target = date(2026, 3, 30)
    [result] = forecast_sales(history, [target], weekly_bias_pct=-0.025, event_multipliers={target: 1.4})
    assert result.forecasted_sales == round(3000.0 * 0.975 * 1.4, 2), result
    assert "bias" in result.basis and "event" in result.basis


def test_missing_history_raises():
    history = _synthetic_history(date(2026, 1, 5), 84)
    try:
        forecast_sales(history, [date(2027, 1, 4)])  # a year later, outside lookback
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for empty lookback window")


def test_backtest_is_exact_on_clean_pattern():
    history = _synthetic_history(date(2026, 1, 5), 112)  # 16 weeks
    report = backtest_accuracy(history, test_start=date(2026, 4, 6), test_end=date(2026, 4, 12))
    assert report["n_days_tested"] == 7, report
    assert report["mean_pct_error"] == 0.0, report
    assert report["mean_abs_pct_error"] == 0.0, report


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("All tests passed.")
