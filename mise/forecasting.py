"""
Sales forecasting engine — Module 1 of Mise.

RULE: This file never references a specific restaurant by name or hardcodes
its numbers. Everything restaurant-specific comes in through `config`
(loaded from restaurant_config.<name>.json) or `historical_sales`.

CURRENT STATE: This is a working but intentionally simple MVP —
day-of-week seasonal average + flat bias correction + event multiplier.
It is a placeholder for your real MTKA model until we wire in your actual
historical data (see "what I need" list). Treat every number this produces
as provisional until it's been checked against real MTKA actuals.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from statistics import mean


@dataclass
class DailySales:
    day: date
    net_sales: float


@dataclass
class ForecastResult:
    day: date
    forecasted_sales: float
    basis: str  # explains how the number was derived, for debugging/trust


def _day_of_week_baseline(historical_sales: list[DailySales], target_day: date, lookback_weeks: int = 8) -> float:
    """Average net sales for the same weekday over the trailing N weeks."""
    same_weekday = [
        rec.net_sales
        for rec in historical_sales
        if rec.day.weekday() == target_day.weekday()
        and rec.day < target_day
        and rec.day >= target_day - timedelta(weeks=lookback_weeks)
    ]
    if not same_weekday:
        raise ValueError(
            f"No historical data for weekday {target_day.strftime('%A')} "
            f"in the {lookback_weeks}-week lookback window. Need more history."
        )
    return mean(same_weekday)


def forecast_sales(
    historical_sales: list[DailySales],
    target_dates: list[date],
    weekly_bias_pct: float = 0.0,
    event_multipliers: dict[date, float] | None = None,
    lookback_weeks: int = 8,
) -> list[ForecastResult]:
    """
    Forecast net sales for each date in target_dates.

    historical_sales: actual daily sales, e.g. from a Focus POS export
    weekly_bias_pct: flat correction (e.g. -0.025 for MTKA's known -2.5% bias)
    event_multipliers: {date: multiplier} for holidays/known events,
                        e.g. {date(2026,11,27): 1.4} for a known-busy day
    """
    event_multipliers = event_multipliers or {}
    results = []

    for target_day in target_dates:
        baseline = _day_of_week_baseline(historical_sales, target_day, lookback_weeks)
        basis = f"{lookback_weeks}wk {target_day.strftime('%A')} avg = {baseline:.2f}"

        adjusted = baseline * (1 + weekly_bias_pct)
        if weekly_bias_pct:
            basis += f", bias {weekly_bias_pct:+.1%}"

        multiplier = event_multipliers.get(target_day, 1.0)
        if multiplier != 1.0:
            adjusted *= multiplier
            basis += f", event x{multiplier}"

        results.append(ForecastResult(day=target_day, forecasted_sales=round(adjusted, 2), basis=basis))

    return results


def backtest_accuracy(historical_sales: list[DailySales], test_start: date, test_end: date, **forecast_kwargs) -> dict:
    """
    Run the forecast against known-past dates and compare to actuals.
    This is how we prove the model is accurate BEFORE trusting it on the future —
    use this against real MTKA data to check the -2.5% bias is still correct.
    """
    test_dates = [test_start + timedelta(days=i) for i in range((test_end - test_start).days + 1)]
    history_before_test = [r for r in historical_sales if r.day < test_start]
    actuals = {r.day: r.net_sales for r in historical_sales if test_start <= r.day <= test_end}

    forecasts = forecast_sales(history_before_test, test_dates, **forecast_kwargs)

    errors = []
    for f in forecasts:
        if f.day in actuals:
            pct_error = (f.forecasted_sales - actuals[f.day]) / actuals[f.day]
            errors.append(pct_error)

    if not errors:
        return {"error": "No overlapping actuals found for the test window."}

    return {
        "mean_pct_error": round(mean(errors), 4),
        "mean_abs_pct_error": round(mean(abs(e) for e in errors), 4),
        "n_days_tested": len(errors),
    }
