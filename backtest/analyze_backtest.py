import sqlite3
import math
import statistics
import json
from datetime import datetime, timezone
import argparse
from pathlib import Path


def load_rows(db_path):
    """
    從 backtest_logs 把需要的欄位抓出來：
    fill_time_ms, equity, should_trade, reduce_only, prices_at_fill
    並依 fill_time_ms 排序
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT
            fill_time_ms,
            equity,
            should_trade,
            reduce_only,
            prices_at_fill
        FROM backtest_logs
        ORDER BY fill_time_ms ASC
        """
    )

    rows = []
    for fill_ms, equity, should_trade, reduce_only, prices_fill in cur.fetchall():
        if fill_ms is None:
            continue

        try:
            prices_at_fill = json.loads(prices_fill) if prices_fill else {}
        except Exception:
            prices_at_fill = {}

        rows.append(
            {
                "fill_time_ms": int(fill_ms),
                "fill_time": datetime.fromtimestamp(
                    int(fill_ms) / 1000, tz=timezone.utc
                ),
                "equity": float(equity) if equity is not None else math.nan,
                "should_trade": (
                    bool(should_trade) if should_trade is not None else False
                ),
                "reduce_only": bool(reduce_only) if reduce_only is not None else False,
                "prices_at_fill": prices_at_fill,
            }
        )

    conn.close()
    return rows


def compute_stats(rows):
    if not rows:
        raise ValueError("no rows loaded")

    # ===== 策略：基本 equity 曲線 =====
    eq_series = [r["equity"] for r in rows if not math.isnan(r["equity"])]
    if not eq_series:
        raise ValueError("no equity data")

    start_equity = eq_series[0]
    end_equity = eq_series[-1]
    total_return = end_equity / start_equity - 1.0

    # 起訖時間
    start_time = min(r["fill_time"] for r in rows if not math.isnan(r["equity"]))
    end_time = max(r["fill_time"] for r in rows if not math.isnan(r["equity"]))

    # ===== Max Drawdown =====
    peak = eq_series[0]
    max_dd = 0.0
    for eq in eq_series:
        if eq > peak:
            peak = eq
        dd = eq / peak - 1.0
        if dd < max_dd:
            max_dd = dd

    # ===== 每日最後一筆 equity → 日報酬 → Sharpe =====
    by_day_eq = {}
    for r in rows:
        eq = r["equity"]
        if math.isnan(eq):
            continue
        d = r["fill_time"].date()
        by_day_eq[d] = eq  # 每天取最後一筆

    days_sorted = sorted(by_day_eq.keys())
    daily_returns = []
    for i in range(1, len(days_sorted)):
        d_prev, d_now = days_sorted[i - 1], days_sorted[i]
        eq_prev, eq_now = by_day_eq[d_prev], by_day_eq[d_now]
        if eq_prev > 0:
            daily_returns.append(eq_now / eq_prev - 1.0)

    if len(daily_returns) >= 2:
        mean_daily = statistics.mean(daily_returns)
        std_daily = statistics.stdev(daily_returns)
        sharpe_annual = (
            (mean_daily / std_daily * math.sqrt(365)) if std_daily > 0 else 0.0
        )
    else:
        mean_daily = float("nan")
        std_daily = float("nan")
        sharpe_annual = float("nan")

    # ===== entries / exits =====
    entries = 0
    exits = 0
    for r in rows:
        if not r["should_trade"]:
            continue
        if r["reduce_only"]:
            exits += 1
        else:
            entries += 1

    # ===== Buy & Hold Sharpe =====
    # 1) 找 DB 中所有有價格的 symbol
    price_symbols = set()
    for r in rows:
        pamap = r.get("prices_at_fill") or {}
        for s in pamap.keys():
            price_symbols.add(s)

    bh_symbol_used = None
    auto_symbol_note = ""

    if price_symbols:
        # 優先用 BTCUSDT
        if "BTCUSDT" in price_symbols:
            bh_symbol_used = "BTCUSDT"
        elif len(price_symbols) == 1:
            bh_symbol_used = next(iter(price_symbols))
        else:
            # 多個 symbol，沒 BTCUSDT，就選排序後第一個，並註明
            bh_symbol_used = sorted(price_symbols)[0]
            auto_symbol_note = " (auto-selected among multiple symbols)"

    # 預設 NaN
    bh_start_price = float("nan")
    bh_end_price = float("nan")
    bh_total_return = float("nan")
    bh_mean_daily = float("nan")
    bh_std_daily = float("nan")
    bh_sharpe_annual = float("nan")

    if bh_symbol_used is not None:
        by_day_price = {}
        for r in rows:
            pamap = r.get("prices_at_fill") or {}
            if bh_symbol_used not in pamap:
                continue
            px = pamap[bh_symbol_used]
            if px is None:
                continue
            d = r["fill_time"].date()
            by_day_price[d] = float(px)  # 每天最後一筆價格

        price_days = sorted(by_day_price.keys())
        if len(price_days) >= 2:
            bh_start_price = by_day_price[price_days[0]]
            bh_end_price = by_day_price[price_days[-1]]
            if bh_start_price > 0:
                bh_total_return = bh_end_price / bh_start_price - 1.0

            bh_daily_rets = []
            for i in range(1, len(price_days)):
                d_prev, d_now = price_days[i - 1], price_days[i]
                px_prev, px_now = by_day_price[d_prev], by_day_price[d_now]
                if px_prev > 0:
                    bh_daily_rets.append(px_now / px_prev - 1.0)

            if len(bh_daily_rets) >= 2:
                bh_mean_daily = statistics.mean(bh_daily_rets)
                bh_std_daily = statistics.stdev(bh_daily_rets)
                bh_sharpe_annual = (
                    (bh_mean_daily / bh_std_daily * math.sqrt(365))
                    if bh_std_daily > 0
                    else 0.0
                )

    return {
        # 策略本身
        "start_time": start_time,
        "end_time": end_time,
        "start_equity": start_equity,
        "end_equity": end_equity,
        "total_return": total_return,
        "max_drawdown": max_dd,
        "entries": entries,
        "exits": exits,
        "mean_daily": mean_daily,
        "std_daily": std_daily,
        "sharpe_annual": sharpe_annual,
        "num_days": len(days_sorted),
        # Buy & Hold
        "bh_symbol": bh_symbol_used,
        "bh_auto_note": auto_symbol_note,
        "bh_start_price": bh_start_price,
        "bh_end_price": bh_end_price,
        "bh_total_return": bh_total_return,
        "bh_mean_daily": bh_mean_daily,
        "bh_std_daily": bh_std_daily,
        "bh_sharpe_annual": bh_sharpe_annual,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze backtest_logs in SQLite DB")
    parser.add_argument("db", help="path to backtest sqlite3 file")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"[ERR] DB not found: {db_path}")
        return

    rows = load_rows(str(db_path))
    if not rows:
        print("[ERR] no rows in backtest_logs")
        return

    stats = compute_stats(rows)

    print("======== Backtest Stats (from DB) ========")
    print(f"DB Path          : {db_path}")
    print(
        f"Period           : {stats['start_time']}  →  {stats['end_time']}  (days={stats['num_days']})"
    )
    print(f"Start Equity     : {stats['start_equity']:.2f}")
    print(f"End   Equity     : {stats['end_equity']:.2f}")
    print(f"Total Return     : {stats['total_return'] * 100: .2f}%")
    print(f"Max Drawdown     : {stats['max_drawdown'] * 100: .2f}%")
    print(f"# Entries        : {stats['entries']}")
    print(f"# Exits          : {stats['exits']}")
    print("------------------------------------------")
    if math.isnan(stats["mean_daily"]):
        print("Mean Daily Ret   : N/A (not enough days)")
        print("Std  Daily Ret   : N/A")
        print("Sharpe (annual)  : N/A")
    else:
        print(f"Mean Daily Ret   : {stats['mean_daily'] * 100: .4f}%")
        print(f"Std  Daily Ret   : {stats['std_daily'] * 100: .4f}%")
        print(f"Sharpe (annual)  : {stats['sharpe_annual']: .3f}")

    print("-------------- Buy & Hold ----------------")
    if stats["bh_symbol"] is None:
        print("Buy & Hold Sharpe: N/A (no price symbol found in DB)")
    else:
        note = stats["bh_auto_note"]
        print(f"Benchmark symbol : {stats['bh_symbol']}{note}")
        if math.isnan(stats["bh_start_price"]) or math.isnan(stats["bh_end_price"]):
            print("BH data          : N/A (not enough price data)")
        else:
            print(f"BH Start Price   : {stats['bh_start_price']:.4f}")
            print(f"BH End   Price   : {stats['bh_end_price']:.4f}")
            print(f"BH Total Return  : {stats['bh_total_return'] * 100: .2f}%")

        if math.isnan(stats["bh_mean_daily"]):
            print("BH Mean Daily    : N/A (not enough days)")
            print("BH Std  Daily    : N/A")
            print("BH Sharpe (ann.) : N/A")
        else:
            print(f"BH Mean Daily    : {stats['bh_mean_daily'] * 100: .4f}%")
            print(f"BH Std  Daily    : {stats['bh_std_daily'] * 100: .4f}%")
            print(f"BH Sharpe (ann.) : {stats['bh_sharpe_annual']: .3f}")


if __name__ == "__main__":
    main()
