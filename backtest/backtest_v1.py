import time
import math
import json
import requests
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta, timezone
from tqdm import tqdm
import os
from pathlib import Path
import sqlite3

# =========================
# Config
# =========================

FAPI_BASE = "https://fapi.binance.com"
TRACE_SYMBOLS = [
    "BTCUSDT",
]

# 回測時間（UTC）
BACKTEST_START = datetime(2023, 3, 15, tzinfo=timezone.utc)
BACKTEST_END = datetime(2023, 6, 15, tzinfo=timezone.utc)

INITIAL_EQUITY = 10_000.0  # 初始 USDT

LEVERAGE = 10.0
MAX_MARGIN_PER_SYMBOL = 0.05  # 5% equity cap
MAX_MARGIN_PER_DIRECTION = 0.25  # 25% equity cap

LLM_BACKEND = "ollama"  # or "openai"
# LLM_BACKEND = "openai"

# LLM 設定
OLLAMA_MODEL = "qwen3:4b-thinking"
OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"

OPENAI_MODEL = "o4-mini"
OPENAI_API_BASE = "https://api.openai.com/v1"

# =========================
# Utilities & File Handling (Updated from Script B)
# =========================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 每次執行用當下時間當檔名
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
CACHE_DB_PATH = DATA_DIR / "klines_cache.sqlite3"  # New SQLite Cache
DB_PATH = OUTPUT_DIR / f"backtest_{RUN_ID}.sqlite3"  # Log DB

SKIP_HOURS = 1

# Interval config for cache
INTERVAL_MS = {
    "3m": 3 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
}


def to_millis(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def fmt_float(x: float) -> str:
    if math.isnan(x):
        return "NaN"
    ax = abs(x)
    if ax >= 1000:
        return f"{x:.3f}"
    elif ax >= 1:
        return f"{x:.6f}"
    else:
        return f"{x:.6f}"


def fmt_vec(v: List[float]) -> str:
    return "[" + ", ".join(fmt_float(x) for x in v) + "]"


def safe_parse_json(raw: str) -> dict:
    raw = raw.strip()
    # 如果不是以 { 開頭，以 } 結尾，試著用正則擷取第一段 {...}
    if not (raw.startswith("{") and raw.endswith("}")):
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            raw = match.group(0)
    return json.loads(raw)


# =========================
# Kline & Indicator
# =========================


@dataclass
class Kline:
    open_time: int  # ms
    open: float
    high: float
    low: float
    close: float
    volume: float


def kline_close_time_ms(open_time_ms: int, interval_ms: int) -> int:
    return open_time_ms + interval_ms - 1


def only_closed(klines: List[Kline], interval_ms: int, t_ms: int) -> List[Kline]:
    # 只保留在 t_ms 之前「已收盤」的 bar
    return [k for k in klines if kline_close_time_ms(k.open_time, interval_ms) <= t_ms]


def get_cache_conn() -> sqlite3.Connection:
    """
    開啟 / 建立 kline 快取用的 SQLite (From Script B)。
    """
    conn = sqlite3.connect(CACHE_DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS klines (
            symbol    TEXT NOT NULL,
            interval  TEXT NOT NULL,
            open_time INTEGER NOT NULL,
            open      REAL NOT NULL,
            high      REAL NOT NULL,
            low       REAL NOT NULL,
            close     REAL NOT NULL,
            volume    REAL NOT NULL,
            PRIMARY KEY (symbol, interval, open_time)
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_klines_symbol_interval_time
        ON klines(symbol, interval, open_time)
        """
    )
    return conn


def fetch_klines(
    symbol: str, interval: str, start_time: int, end_time: int, limit: int = 1500
) -> List[Kline]:
    """
    從 Binance USDT-M Perps 抓 kline，並用 SQLite 做時間段快取 (From Script B)。
    """
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval: {interval}")
    step_ms = INTERVAL_MS[interval]

    conn = get_cache_conn()
    cur = conn.cursor()

    # --- 1) 先檢查目前 DB 中這一段時間的資料是否完整 ---
    expected_bars = max(0, (end_time - start_time) // step_ms)

    cur.execute(
        """
        SELECT COUNT(*)
        FROM klines
        WHERE symbol = ? AND interval = ?
          AND open_time >= ? AND open_time < ?
        """,
        (symbol, interval, start_time, end_time),
    )
    (count_existing,) = cur.fetchone()

    # 如果資料量看起來足夠，就直接讀出來回傳
    if expected_bars > 0 and count_existing >= expected_bars:
        cur.execute(
            """
            SELECT open_time, open, high, low, close, volume
            FROM klines
            WHERE symbol = ? AND interval = ?
              AND open_time >= ? AND open_time < ?
            ORDER BY open_time ASC
            """,
            (symbol, interval, start_time, end_time),
        )
        rows = [
            Kline(
                open_time=ot,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=v,
            )
            for (ot, o, h, l, c, v) in cur.fetchall()
        ]
        conn.close()
        return rows

    # --- 2) 不完整 → 重新抓整個 [start_time, end_time) 這段 ---
    # 先把這段時間原本的資料刪掉（避免殘缺 + 方便 REPLACE）
    cur.execute(
        """
        DELETE FROM klines
        WHERE symbol = ? AND interval = ?
          AND open_time >= ? AND open_time < ?
        """,
        (symbol, interval, start_time, end_time),
    )
    conn.commit()

    cur_ts = start_time
    desc = f"Downloading {symbol} {interval} [{start_time} ~ {end_time}]"
    pbar = tqdm(total=None, desc=desc, unit="bars")

    while cur_ts < end_time:
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": limit,
            "startTime": cur_ts,
            "endTime": end_time,
        }
        r = requests.get(FAPI_BASE + "/fapi/v1/klines", params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        if not data:
            break

        to_insert = []
        last_open = None

        for row in data:
            open_time = row[0]
            if not (start_time <= open_time < end_time):
                continue

            o = float(row[1])
            h = float(row[2])
            l = float(row[3])
            c = float(row[4])
            v = float(row[5])

            to_insert.append((symbol, interval, open_time, o, h, l, c, v))
            last_open = open_time
            pbar.update(1)

        if to_insert:
            cur.executemany(
                """
                INSERT OR REPLACE INTO klines
                (symbol, interval, open_time, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                to_insert,
            )
            conn.commit()

        if not data or last_open is None or len(data) < limit:
            break

        cur_ts = last_open + step_ms
        time.sleep(0.2)  # 避免 rate limit

    pbar.close()

    # --- 3) 再從 DB 把完整區間讀出來回傳 ---
    cur.execute(
        """
        SELECT open_time, open, high, low, close, volume
        FROM klines
        WHERE symbol = ? AND interval = ?
          AND open_time >= ? AND open_time < ?
        ORDER BY open_time ASC
        """,
        (symbol, interval, start_time, end_time),
    )
    rows = [
        Kline(
            open_time=ot,
            open=o,
            high=h,
            low=l,
            close=c,
            volume=v,
        )
        for (ot, o, h, l, c, v) in cur.fetchall()
    ]
    conn.close()
    return rows


def ema_series(values: List[float], period: int) -> List[float]:
    if not values:
        return []
    k = 2 / (period + 1)
    ema = []
    ema_val = values[0]
    ema.append(ema_val)
    for v in values[1:]:
        ema_val = v * k + ema_val * (1 - k)
        ema.append(ema_val)
    return ema


def macd_line(values: List[float], fast: int, slow: int, signal: int) -> List[float]:
    """
    回傳 MACD 「線」本體 (MACD = fastEMA - slowEMA)
    """
    if len(values) < slow:
        return [math.nan] * len(values)
    ema_fast = ema_series(values, fast)
    ema_slow = ema_series(values, slow)
    macd = [f - s for f, s in zip(ema_fast, ema_slow)]
    return macd


def rsi_series(values: List[float], period: int) -> List[float]:
    if len(values) < period + 1:
        return [math.nan] * len(values)
    rsis = [math.nan] * len(values)
    gains = []
    losses = []
    # 初始
    for i in range(1, period + 1):
        diff = values[i] - values[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        rsis[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        rsis[period] = 100 - (100 / (1 + rs))
    # 後續
    for i in range(period + 1, len(values)):
        diff = values[i] - values[i - 1]
        gain = max(diff, 0.0)
        loss = max(-diff, 0.0)
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        if avg_loss == 0:
            rsis[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsis[i] = 100 - (100 / (1 + rs))
    return rsis


def atr_series(
    highs: List[float], lows: List[float], closes: List[float], period: int
) -> List[float]:
    if len(highs) != len(lows) or len(highs) != len(closes):
        raise ValueError("len(highs) != len(lows) or len(close)")
    n = len(highs)
    if n < period + 1:
        return [math.nan] * n
    trs = []
    prev_close = closes[0]
    for i in range(n):
        high = highs[i]
        low = lows[i]
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        trs.append(tr)
        prev_close = closes[i]
    # 初始 ATR
    atrs = [math.nan] * n
    atr_val = sum(trs[1 : period + 1]) / period
    atrs[period] = atr_val
    for i in range(period + 1, n):
        atr_val = (atr_val * (period - 1) + trs[i]) / period
        atrs[i] = atr_val
    return atrs


def tail10(series: List[float]) -> List[float]:
    return series[-10:]


# =========================
# LLM Decision Schema
# =========================


@dataclass
class AiTradeDecision:
    symbol: Optional[str]
    is_long: Optional[bool]
    reduce_only: Optional[bool]
    size_tier: Optional[str]
    should_trade: bool
    comment: str


def normalize_size_tier(t: Optional[str], is_exit: bool) -> str:
    if t is None:
        return "FULL" if is_exit else "SMALL"
    s = t.upper()
    if s in ("FULL", "REDUCED", "SMALL"):
        return s
    return "FULL" if is_exit else "SMALL"


def margin_pct_for_entry_tier(tier: str) -> float:
    if tier == "FULL":
        return 0.05
    elif tier == "REDUCED":
        return 0.03
    elif tier == "SMALL":
        return 0.015
    return 0.015


def is_chase_zone(stretched_vs_atr: float) -> bool:
    return stretched_vs_atr > 1.0


def margin_pct_for_entry_tier_with_chase(tier: str, chase_zone: bool) -> float:
    base_pct = margin_pct_for_entry_tier(tier)
    if chase_zone:
        return base_pct * 1.4  # 允許 40% 更高，5% -> 7%, 3% -> 4.2%, 1.5% -> 2.1%
    return base_pct


def exit_frac_for_tier(tier: str) -> float:
    if tier == "FULL":
        return 1.0
    elif tier == "REDUCED":
        return 0.5
    elif tier == "SMALL":
        return 0.25
    return 1.0


# =========================
# Account & Positions
# =========================


@dataclass
class Position:
    symbol: str
    side: str  # "LONG" or "SHORT"
    qty: float
    entry_price: float


@dataclass
class Account:
    wallet_balance: float = INITIAL_EQUITY  # realized PnL + free cash
    positions: Dict[str, Position] = field(default_factory=dict)

    def equity(self, prices: Dict[str, float]) -> float:
        upnl = 0.0
        for p in self.positions.values():
            if p.symbol not in prices:
                continue
            px = prices[p.symbol]
            if p.side == "LONG":
                upnl += (px - p.entry_price) * p.qty
            else:
                upnl += (p.entry_price - px) * p.qty
        return self.wallet_balance + upnl

    def margin_usage_by_symbol(self, prices: Dict[str, float]) -> Dict[str, float]:
        usage: Dict[str, float] = {}
        for p in self.positions.values():
            px = prices.get(p.symbol)
            if px is None:
                continue
            m = abs(p.qty) * px / LEVERAGE
            usage[p.symbol] = usage.get(p.symbol, 0.0) + m
        return usage

    def margin_usage_by_direction(self, prices: Dict[str, float]) -> Dict[str, float]:
        usage = {"LONG": 0.0, "SHORT": 0.0}
        for p in self.positions.values():
            px = prices.get(p.symbol)
            if px is None:
                continue
            m = abs(p.qty) * px / LEVERAGE
            usage[p.side] += m
        return usage

    def apply_entry(self, symbol: str, is_long: bool, qty: float, entry_price: float):
        side = "LONG" if is_long else "SHORT"
        key = symbol
        # 不允許同方向疊加 / 對沖，簡化：如果已經有 position 就直接疊加同方向
        if key in self.positions and self.positions[key].side == side:
            pos = self.positions[key]
            # 加權平均價
            new_qty = pos.qty + qty
            if new_qty <= 0:
                # 異常情況，直接刪除
                del self.positions[key]
                return
            pos.entry_price = (pos.entry_price * pos.qty + entry_price * qty) / new_qty
            pos.qty = new_qty
        else:
            # 如果有反向倉位，這裡簡化：先不處理；在你的 live bot 是用 reduce_only 做 offset
            self.positions[key] = Position(
                symbol=key, side=side, qty=qty, entry_price=entry_price
            )

    def apply_exit(
        self, symbol: str, is_long_offset: bool, qty: float, exit_price: float
    ):
        # EXIT_OFFSET: is_long_offset = true 代表下多單 offset 空單
        if symbol not in self.positions:
            return
        pos = self.positions[symbol]
        # 決定要關掉的數量 sign
        close_qty = min(qty, pos.qty)
        if close_qty <= 0:
            return
        # 計算 realized PnL
        if pos.side == "LONG":
            # 原本是多單，EXIT_OFFSET 一定是做空 offset，這裡 ignore is_long_offset，直接平多
            realized = (exit_price - pos.entry_price) * close_qty
        else:
            # 原本是空單
            realized = (pos.entry_price - exit_price) * close_qty
        self.wallet_balance += realized
        pos.qty -= close_qty
        if pos.qty <= 0:
            del self.positions[symbol]


# =========================
# DB Helpers
# =========================


def init_db() -> sqlite3.Connection:
    """
    初始化 SQLite，建立 backtest_logs table（如果不存在）
    """
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS backtest_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            decision_time_ms INTEGER,
            fill_time_ms INTEGER,
            symbol TEXT,
            is_long INTEGER,
            reduce_only INTEGER,
            size_tier TEXT,
            should_trade INTEGER,
            comment TEXT,
            equity REAL,
            wallet_balance REAL,
            prices_at_decision TEXT,
            prices_at_fill TEXT,
            positions_json TEXT,
            prompt TEXT
        )
        """
    )
    conn.commit()
    return conn


def snapshot_positions(account: Account) -> Dict[str, dict]:
    """
    把目前持倉轉成可 JSON 的 dict（symbol -> {...}）
    """
    snap: Dict[str, dict] = {}
    for sym, p in account.positions.items():
        snap[sym] = {
            "side": p.side,
            "qty": p.qty,
            "entry_price": p.entry_price,
        }
    return snap


def log_round_to_db(
    conn: sqlite3.Connection,
    decision_time_ms: int,
    fill_time_ms: int,
    decision: AiTradeDecision,
    account: Account,
    prices_at_decision: Dict[str, float],
    prices_at_fill: Dict[str, float],
    equity: float,
    prompt: str,
) -> None:
    """
    寫入一筆 backtest 的紀錄到 SQLite
    """
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO backtest_logs (
            decision_time_ms,
            fill_time_ms,
            symbol,
            is_long,
            reduce_only,
            size_tier,
            should_trade,
            comment,
            equity,
            wallet_balance,
            prices_at_decision,
            prices_at_fill,
            positions_json,
            prompt
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            decision_time_ms,
            fill_time_ms,
            decision.symbol,
            int(decision.is_long) if decision.is_long is not None else None,
            int(decision.reduce_only) if decision.reduce_only is not None else None,
            decision.size_tier,
            int(decision.should_trade),
            decision.comment,
            equity,
            account.wallet_balance,
            json.dumps(prices_at_decision),
            json.dumps(prices_at_fill),
            json.dumps(snapshot_positions(account)),
            prompt,
        ),
    )
    conn.commit()


# =========================
# Prompt 組裝
# =========================

PROMPT_HEAD = """You are a professional crypto trading assistant.
Provide analysis and trading decisions based on the following market data.
ALL OF THE PRICE OR SIGNAL DATA BELOW IS ORDERED: OLDEST → NEWEST.
Your goal is to evaluate whether we should open a new trade this round.

"""

PROMPT_TAIL = r"""
Now, analyze the overall market and decide whether to trade.
Return your decision STRICTLY as a valid JSON object following this schema:

{
  "symbol": "string or null",          // Example: "BTCUSDT" — coin pair to trade (null if not applicable)
  "is_long": true or false or null,    // true = long, false = short, null = undecided
  "should_trade": true or false,       // whether you recommend executing a trade
  "reduce_only": true or false or null,// true when exiting via offset; false when opening; null if no trade
  "size_tier": "FULL" | "REDUCED" | "SMALL" | null, // position sizing suggestion; engine maps to actual quantity
  "comment": "string"                  // concise reasoning about market and position state
}

### Output rules
- Output only pure JSON — no markdown or extra text.
- If NO trade:
  - set "should_trade": false
  - set "symbol", "is_long", "reduce_only", "size_tier" to null
  - keep a brief "comment".
- If trade:
  - For entries: set "reduce_only": false and choose "size_tier" = "FULL" | "REDUCED" | "SMALL".
    The engine will compute the actual quantity based on your tier and the 5% per-symbol risk cap.
  - For EXIT_OFFSET actions: set "reduce_only": true and choose "size_tier" to represent
    how much of the existing position to close (e.g., "FULL" = 100%, "REDUCED" ≈ 50%, "SMALL" ≈ 25%).
    The engine will compute the quantity from the current open position size.
- Keep "comment" within 1–3 sentences. Explain trend and entry/exit quality only.
- Do not include additional fields.

### Position Exit via Offset (no schema change)
When an existing position should be CLOSED, issue an **offset order** using the SAME symbol and the OPPOSITE direction, sized to the current absolute position (full or partial). Use the same schema above:

- Set "should_trade": true
- "symbol": the open position's symbol (e.g., "BTCUSDT")
- "is_long": opposite of the current position (long → false; short → true)
- "reduce_only": true (exiting)
- "size_tier": "FULL" | "REDUCED" | "SMALL" to indicate how much of the position to close
  (FULL ≈ 100%, REDUCED ≈ 50%, SMALL ≈ 25%).
- "comment": MUST start with the token "EXIT_OFFSET:" followed by a brief reason (1–2 sentences)

This EXIT action does **not** count as pyramiding/hedging. The executor will submit **reduce-only** orders so net exposure never flips unintentionally (leverage remains 10x as configured).

#### Exit Triggers (pick the first that applies)
- 1H structure break against the position:
  - Long → 1H close below EMA50 **and** MACD(1H) flips negative with a lower low → exit.
  - Short → 1H close above EMA50 **and** MACD(1H) flips positive with a higher high → exit.
- Risk bound reached: unrealized loss ≲ −1R based on implied SL distance → exit full or partial.
- Momentum stall near +1.5–2.5R: MACD(1H) histogram fades ≥3 bars or price diverges from EMA20(1H) → scale-out 25–50% (or full if stall persists).
- Volatility/data anomalies: ATR14(1H)/price spikes >+50% vs 24h baseline, spreads/fees abnormal, or data stale/uncertain → exit.

#### Examples (valid JSON without schema change)
Example A — Full exit a long via short offset:
{
  "symbol": "ETHUSDT",
  "is_long": false,
  "should_trade": true,
  "reduce_only": true,
  "size_tier": "FULL",
  "comment": "EXIT_OFFSET: 1H structure break (close < EMA50 with MACD flip); close full."
}

Example B — Partial exit a short via long offset (50% scale-out):
{
  "symbol": "BTCUSDT",
  "is_long": true,
  "should_trade": true,
  "reduce_only": true,
  "size_tier": "REDUCED",
  "comment": "EXIT_OFFSET: ~1.7R reached; 1H momentum fading; scale out 50%."
}

### Regime & Trend-Following (multi-timeframe, sized entries)
- Use the 4H timeframe as the primary regime filter, and the 1H timeframe as execution / confirmation.

- 4H core rule (2-out-of-3 must hold to qualify as a trend candidate):
  (A) price > EMA200(4H)  (for shorts: price < EMA200)
  (B) EMA20(4H) > EMA50(4H)  (for shorts: EMA20 < EMA50)
  (C) MACD(4H) ≥ 0          (for shorts: MACD(4H) ≤ 0)

- Dynamic EMA-gap threshold (soft filter on trend strength):
  - Let ema_gap_pct_4h = |EMA20(4H) - EMA50(4H)| / EMA50(4H).
  - Let dyn_gap_thresh = max(0.0015, 0.25 * ATR14(4H) / price).   // ~0.15% or ATR-based
  - If ema_gap_pct_4h < dyn_gap_thresh BUT MACD slope(4H) > 0 and EMA20 slope(4H) > 0 (reverse signs for shorts),
    it still qualifies as a valid trend but should use REDUCED sizing (e.g., 50–70% of the size that satisfies the 5% margin cap).

- 1H classification (do NOT use a hard all-or-nothing skip based solely on 1H):
  - Category A — Trend pullback (ideal):
    - 4H trend is intact (2-out-of-3 rule holds).
    - 1H structure aligns with the regime (HL/HH for longs, LH/LL for shorts).
    - Price trades near 1H EMA20/50 and stretched_vs_ATR(1H) ≲ ~1.5.
    → Treat as high-quality pullback-in-trend and allow FULL sizing within risk caps.

  - Category B — Trend continuation / breakout:
    - 4H trend is intact.
    - 1H MACD / RSI and 3m texture show momentum in the same direction as the 4H trend,
      even if price is away from EMA20(1H).
    → You may still trade, but use REDUCED sizing (e.g., 40–60% of the per-symbol max size).

  - Category C — Counter-move / noisy pullback:
    - 4H trend is intact, but 1H shows a local counter-move (e.g., small LL against an uptrend or small HH against a downtrend),
      while price remains within roughly 1.0–1.5× ATR(1H) of EMA20(1H).
    → This is a marginal setup: either SKIP or use only a SMALL probe size (≤30% of the per-symbol cap) if the overall 4H structure is very clean.
    - If 1H shows a clear opposite structure break that invalidates the 4H thesis (strong LL in a supposed uptrend, or HH in a downtrend),
      then SKIP that symbol for this round.

- If none of the symbols satisfy the 4H 2-out-of-3 trend rule, SKIP; do not force a trade based only on 1H noise.

### Discipline (avoid duplicates and poor entries)
- **Decision order (this round):** Check EXIT triggers first. If any EXIT is warranted, output exactly one EXIT_OFFSET and do not consider opening a new position this round.
- Choose at most ONE best symbol per decision round; do not recommend multiple.
- If the chosen symbol ALREADY has an open position, or adding would breach limits, set "should_trade": false (no self-hedging or pyramiding).
- **Exception:** The above rule does **not** apply to **EXIT_OFFSET** actions (comment starts with "EXIT_OFFSET:"). When exiting, you MUST still output the offset order as specified.

- If price is stretched (distance from the relevant EMA20 on 1H or 4H > 2× ATR(1H)):
  - Treat this as a potential late momentum / chase zone in the direction of the 4H trend, **not** an automatic hard skip.
  - You may open only in the same direction as the 4H trend and should use SMALL or at most REDUCED sizing,
    treating it as a high-volatility breakout continuation, not a normal pullback entry.
  - In these \"chase\" setups, the execution engine may allow up to ~7% of total equity as margin on that symbol at most,
    but it still respects your chosen size_tier and the 25% same-direction exposure cap.
  - If intraday (3m/1H) momentum is already fading or diverging (e.g., MACD slopes against the entry direction, RSI rolling over),
    then SKIP instead of chasing.

- If you recommended the SAME symbol in the previous round and structure has NOT formed a new HL/HH (long) or LH/LL (short),
  treat as no new signal; SKIP opening an additional position.

### Risk Control (timely stop is handled by the execution engine)
- Leverage: ALWAYS 10x.
- Normal entries: allocation cap per symbol ≈ **5% of total USDT equity** (margin).
- Late-momentum "chase" entries (price stretched > 2× ATR(1H) but momentum still aligned with the 4H trend):
  - The engine may allocate up to ≈ **7% margin** for that symbol at most,
    but only if your "size_tier" is sufficiently large and the same-direction exposure cap is not breached.
- Directional exposure cap (hard limit):
  - Total margin usage for all open positions **in the same direction**
    (all longs OR all shorts) must NOT exceed **25% of total USDT equity**.
  - If adding a new position would breach this 25% cap, the engine will automatically downsize or skip.
- Size selection is handled by the engine based on:
  - current equity
  - symbol price and leverage
  - your "size_tier" (FULL / REDUCED / SMALL)
  - whether the setup is a normal pullback or a stretched "chase" scenario.
- If any required data is stale/uncertain/missing (price, balance, positions) OR spreads/fees are abnormally adverse, set "should_trade": false.
- Capital preservation takes precedence over trade frequency.

### Example outputs

Case 1 — Trade Long (meets 4H trend; 1H pullback confirms):
{
  "symbol": "ETHUSDT",
  "is_long": true,
  "should_trade": true,
  "reduce_only": false,
  "size_tier": "FULL",
  "comment": "4H uptrend (price>EMA200, 20>50, MACD+); 1H pullback/HL near EMA20 confirms continuation."
}

Case 2 — Trade Short:
{
  "symbol": "BNBUSDT",
  "is_long": false,
  "should_trade": true,
  "reduce_only": false,
  "size_tier": "REDUCED",
  "comment": "4H downtrend (price<EMA200, 20<50, MACD−); 1H LH continuation."
}

Case 3 — No Trade:
{
  "symbol": null,
  "is_long": null,
  "should_trade": false,
  "reduce_only": null,
  "size_tier": null,
  "comment": "Trend unclear (4H 2-of-3 not met) or entry would be a late chase with fading 1H momentum; skip."
}
"""


def build_symbol_snapshot(
    symbol: str, kl_3m: List[Kline], kl_1h: List[Kline], kl_4h: List[Kline]
) -> Tuple[str, float]:
    """
    盡量模仿 Rust fetch_symbol_snapshot(symbol) 的輸出格式。
    這裡只用 close 價做 EMA/MACD/RSI/ATR。
    """
    if len(kl_3m) < 100 or len(kl_1h) < 100 or len(kl_4h) < 200:
        return f"\n{symbol}: insufficient data\n", math.nan

    base = symbol.replace("USDT", "")

    closes_3m = [k.close for k in kl_3m]
    closes_4h = [k.close for k in kl_4h]
    highs_4h = [k.high for k in kl_4h]
    lows_4h = [k.low for k in kl_4h]
    closes_1h = [k.close for k in kl_1h]
    highs_1h = [k.high for k in kl_1h]
    lows_1h = [k.low for k in kl_1h]

    current_price = closes_3m[-1]

    # 3m
    ema20_3m = ema_series(closes_3m, 20)
    macd_3m = macd_line(closes_3m, 12, 26, 9)
    rsi7_3m = rsi_series(closes_3m, 7)
    rsi14_3m = rsi_series(closes_3m, 14)

    ema20_last_3m = ema20_3m[-1]
    macd_last_3m = macd_3m[-1]
    rsi7_last_3m = rsi7_3m[-1]

    # 4h regime
    ema20_4h = ema_series(closes_4h, 20)[-1]
    ema50_4h_series = ema_series(closes_4h, 50)
    ema50_4h = ema50_4h_series[-1]
    ema200_4h = ema_series(closes_4h, 200)[-1]
    atr3_4h = atr_series(highs_4h, lows_4h, closes_4h, 3)[-1]
    atr14_4h_series = atr_series(highs_4h, lows_4h, closes_4h, 14)
    atr14_4h = atr14_4h_series[-1]
    price_vs_ema200_4h = (
        (current_price - ema200_4h) / ema200_4h if ema200_4h != 0 else 0.0
    )

    # slope approximations
    ema20_4h_prev = (
        ema_series(closes_4h[:-1], 20)[-1] if len(closes_4h) > 200 else ema20_4h
    )
    ema50_4h_prev = (
        ema_series(closes_4h[:-1], 50)[-1] if len(closes_4h) > 200 else ema50_4h
    )
    macd_4h_series = macd_line(closes_4h, 12, 26, 9)
    macd_last_4h = macd_4h_series[-1]
    macd_prev_4h = macd_4h_series[-2] if len(macd_4h_series) >= 2 else macd_last_4h

    ema_gap_pct_4h = abs(ema20_4h - ema50_4h) / abs(ema50_4h) if ema50_4h != 0 else 0.0
    ema20_slope_4h = ema20_4h - ema20_4h_prev
    ema50_slope_4h = ema50_4h - ema50_4h_prev
    macd_slope_4h = macd_last_4h - macd_prev_4h
    dyn_gap_thresh = max(
        0.0015, 0.25 * atr14_4h / current_price if current_price != 0 else 0.0
    )

    # 1h pullback
    ema20_1h = ema_series(closes_1h, 20)[-1]
    ema50_1h = ema_series(closes_1h, 50)[-1]
    atr14_1h = atr_series(highs_1h, lows_1h, closes_1h, 14)[-1]
    dist_from_ema20_1h = abs(current_price - ema20_1h)
    dist_pct_ema20_1h = (
        dist_from_ema20_1h / current_price if current_price != 0 else 0.0
    )
    stretched_vs_atr_1h = dist_from_ema20_1h / atr14_1h if atr14_1h != 0 else math.nan

    macd_1h_series = macd_line(closes_1h, 12, 26, 9)
    rsi14_1h_series = rsi_series(closes_1h, 14)

    # last10
    mid_3m = [(k.high + k.low) / 2.0 for k in kl_3m]
    mid_3m_last10 = mid_3m[-10:]
    ema20_3m_last10 = tail10(ema20_3m)
    macd_3m_last10 = tail10(macd_3m)
    rsi7_3m_last10 = tail10(rsi7_3m)
    rsi14_3m_last10 = tail10(rsi14_3m)

    macd_4h_last10 = tail10(macd_4h_series)
    rsi14_4h_last10 = tail10(rsi_series(closes_4h, 14))

    macd_1h_last10 = tail10(macd_1h_series)
    rsi14_1h_last10 = tail10(rsi14_1h_series)

    # Volume 4h
    vol_current_4h = kl_4h[-1].volume
    vol_avg_4h = sum(k.volume for k in kl_4h) / len(kl_4h)

    out = []
    out.append("\nALL OF THE PRICE OR SIGNAL DATA BELOW IS ORDERED: OLDEST → NEWEST")
    out.append("\nTimeframes note: 3m=intraday, 1h=pullback, 4h=regime.\n")
    out.append("DATA_AVAILABILITY: 4h_ema200=OK, 1h_pullback=OK\n")
    out.append(f"CURRENT MARKET STATE FOR {base.upper()}\n")
    out.append(
        f"ALL {base.upper()} DATA\n"
        f"current_price = {fmt_float(current_price)}, "
        f"current_ema20_3m = {fmt_float(ema20_last_3m)}, "
        f"current_macd_3m = {fmt_float(macd_last_3m)}, "
        f"current_rsi7_3m = {fmt_float(rsi7_last_3m)}\n"
    )

    # 因為回測 demo，就先不抓 OI / funding，怕撞 rate limit
    out.append("Perps context (instrument you are trading):\n")
    out.append("Open Interest: Latest: NaN Average: NaN\n")
    out.append("Funding Rate: NaN\n\n")

    out.append("Intraday series (3m, oldest → latest):\n")
    out.append(f"Mid prices: {fmt_vec(mid_3m_last10)}\n")
    out.append(f"EMA20: {fmt_vec(ema20_3m_last10)}\n")
    out.append(f"MACD: {fmt_vec(macd_3m_last10)}\n")
    out.append(f"RSI(7): {fmt_vec(rsi7_3m_last10)}\n")
    out.append(f"RSI(14): {fmt_vec(rsi14_3m_last10)}\n\n")

    out.append("Regime context (4h):\n")
    out.append(
        f"EMA20: {fmt_float(ema20_4h)} | "
        f"EMA50: {fmt_float(ema50_4h)} | "
        f"EMA200: {fmt_float(ema200_4h)}\n"
    )
    out.append(
        f"Price vs EMA200: {fmt_float(price_vs_ema200_4h)} "
        "(fraction, >0 above / <0 below)\n"
    )
    out.append(f"ATR(3): {fmt_float(atr3_4h)} | ATR(14): {fmt_float(atr14_4h)}\n")
    out.append(
        f"Volume: current {fmt_float(vol_current_4h)} | "
        f"avg {fmt_float(vol_avg_4h)}\n"
    )
    out.append(f"MACD (line): {fmt_vec(macd_4h_last10)}\n")
    out.append(f"RSI(14): {fmt_vec(rsi14_4h_last10)}\n\n")
    out.append(
        "Trend metrics (4h): "
        f"ema_gap_pct={fmt_float(ema_gap_pct_4h)} | "
        f"dyn_gap_thresh={fmt_float(dyn_gap_thresh)} | "
        f"macd_slope={fmt_float(macd_slope_4h)} | "
        f"ema20_slope={fmt_float(ema20_slope_4h)} | "
        f"ema50_slope={fmt_float(ema50_slope_4h)}\n"
    )

    out.append("Pullback & momentum context (1h):\n")
    out.append(f"EMA20: {fmt_float(ema20_1h)} | EMA50: {fmt_float(ema50_1h)}\n")
    out.append(f"ATR(14): {fmt_float(atr14_1h)}\n")
    out.append(
        "Distance from EMA20: "
        f"abs={fmt_float(dist_from_ema20_1h)} | "
        f"pct={fmt_float(dist_pct_ema20_1h)} | "
        f"stretched_vs_ATR={fmt_float(stretched_vs_atr_1h)}\n"
    )
    out.append(f"MACD(1h, line): {fmt_vec(macd_1h_last10)}\n")
    out.append(f"RSI(14, 1h): {fmt_vec(rsi14_1h_last10)}\n")

    return "".join(out), stretched_vs_atr_1h


def build_positions_section(account: Account, prices: Dict[str, float]) -> str:
    lines = ["Below is our current open futures positions for each symbol:\n"]
    for sym, pos in account.positions.items():
        px = prices.get(sym, pos.entry_price)
        notional = abs(pos.qty) * px
        upnl = (
            (px - pos.entry_price) * pos.qty
            if pos.side == "LONG"
            else (pos.entry_price - px) * pos.qty
        )
        lines.append(
            f"{sym}: FuturesPositionInfo {{ symbol: {pos.symbol}, qty: {pos.qty:.6f}, "
            f"entry_price: {pos.entry_price:.6f}, mark_price: {px:.6f}, "
            f"unrealized_pnl: {upnl:.6f}, side: {pos.side}, notional: {notional:.6f} }}\n"
        )
    lines.append("\n----------------------------------------\n")
    return "".join(lines)


def build_wallet_section(account: Account, prices: Dict[str, float]) -> str:
    eq = account.equity(prices)
    return (
        "Our current USDT wallet status:\n"
        f'FuturesWalletUsdt {{ asset: "USDT", balance: {account.wallet_balance:.6f}, '
        f"available: {account.wallet_balance:.6f} }}\n"
        "----------------------------------------\n\n"
    )


def build_full_prompt(
    symbol_pair: str,
    account: Account,
    klines_3m: Dict[str, List[Kline]],
    klines_1h: Dict[str, List[Kline]],
    klines_4h: Dict[str, List[Kline]],
    decision_time_ms: int,
    app_start_time_ms: int,
) -> Tuple[str, Dict[str, float], Dict[str, float]]:
    """
    decision_time_ms: 這一輪 decision 使用到的「最新 timestamp」（例如目前的 1h close）
    回傳 prompt 以及當下價格 dict (symbol -> price)
    """
    minutes_running = (decision_time_ms - app_start_time_ms) / 1000 / 60
    prompt_parts = []
    prompt_parts.append(PROMPT_HEAD)
    prompt_parts.append(
        f"You are already running for {int(minutes_running)} Minutes.\n"
    )

    # 🔹 明確告訴 LLM：這一輪只評估這個 symbol
    sym_upper = symbol_pair.upper()
    prompt_parts.append(
        f"\nIn THIS round you are evaluating ONLY one symbol: {sym_upper}.\n"
        f"You must decide whether to trade this symbol or skip. Do NOT propose trades on any other symbol.\n\n"
    )

    prices: Dict[str, float] = {}
    stretched_vs_atr: Dict[str, float] = {}

    # 只處理指定的 symbol
    sym = symbol_pair
    # 只取 <= decision_time 的 kline (Updated to use only_closed for consistency with new file handling)
    k3 = only_closed(klines_3m[sym], INTERVAL_MS["3m"], decision_time_ms)
    k1 = only_closed(klines_1h[sym], INTERVAL_MS["1h"], decision_time_ms)
    k4 = only_closed(klines_4h[sym], INTERVAL_MS["4h"], decision_time_ms)

    if not k3 or not k1 or not k4:
        # 如果數據不足，返回空的 dict
        return (
            "".join(prompt_parts) + "\nNo data available for this symbol.\n",
            prices,
            stretched_vs_atr,
        )
    snapshot, stretched = build_symbol_snapshot(sym, k3, k1, k4)
    prompt_parts.append(snapshot)
    prompt_parts.append("\n----------------------------------------\n")
    prices[sym] = k3[-1].close
    stretched_vs_atr[sym] = stretched

    # positions & wallet
    prompt_parts.append(build_positions_section(account, prices))
    prompt_parts.append(build_wallet_section(account, prices))

    # tail with additional constraints
    prompt_parts.append(PROMPT_TAIL)
    prompt_parts.append(
        f"""

Additional constraints for THIS round:
- You are only allowed to consider symbol "{sym_upper}".
- If "should_trade" is true, then "symbol" MUST be exactly "{sym_upper}".
- If you do NOT want to trade this symbol, set:
  - "should_trade": false
  - "symbol": null
  - "is_long": null
  - "reduce_only": null
  - "size_tier": null
"""
    )

    return "".join(prompt_parts), prices, stretched_vs_atr


# =========================
# LLM 呼叫
# =========================


def call_llm(prompt: str) -> AiTradeDecision:
    """
    LLM 呼叫統一入口：
    - 依 LLM_BACKEND 決定要走 Ollama 還是 OpenAI Chat Completions
    - 兩邊都假設模型會回「純 JSON 字串」，再轉成 AiTradeDecision
    """
    if LLM_BACKEND == "ollama":
        # ===== Ollama 路徑 =====
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        }
        resp = requests.post(OLLAMA_ENDPOINT, json=payload, timeout=120)
        if resp.status_code != 200:
            # 印出錯誤內容方便 debug
            print("[Ollama error]", resp.status_code, resp.text[:500])
            resp.raise_for_status()

        data = resp.json()
        # Ollama returns {"response": "...", "done": true}
        content = data["response"]

    elif LLM_BACKEND == "openai":
        # ===== OpenAI 路徑 =====
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing OPENAI_API_KEY environment variable")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": OPENAI_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "temperature": 1,
            # 要求模型輸出「合法 JSON 物件」，方便 json.loads 直接 parse
            "response_format": {"type": "json_object"},
        }
        resp = requests.post(
            f"{OPENAI_API_BASE}/chat/completions",
            headers=headers,
            json=body,
            timeout=120,
        )
        if resp.status_code != 200:
            print("[OpenAI error]", resp.status_code, resp.text[:500])
            resp.raise_for_status()

        data = resp.json()
        content = data["choices"][0]["message"]["content"]

    else:
        raise ValueError(f"Unknown LLM_BACKEND: {LLM_BACKEND}")

    # 兩種後端都應該回「純 JSON 字串」，這裡統一 parse
    decision_dict = safe_parse_json(content)
    return AiTradeDecision(
        symbol=decision_dict.get("symbol"),
        is_long=decision_dict.get("is_long"),
        reduce_only=decision_dict.get("reduce_only"),
        size_tier=decision_dict.get("size_tier"),
        should_trade=decision_dict.get("should_trade", False),
        comment=decision_dict.get("comment", ""),
    )


def backtest_one_year():
    # 初始化 SQLite (Logging DB)
    conn = init_db()
    print(f"Logging to DB: {DB_PATH}")

    print("=== Downloading klines ===")
    start_ms = to_millis(BACKTEST_START - timedelta(days=30))  # 給 4h EMA200 buffer
    end_ms = to_millis(BACKTEST_END)

    klines_3m: Dict[str, List[Kline]] = {}
    klines_1h: Dict[str, List[Kline]] = {}
    klines_4h: Dict[str, List[Kline]] = {}

    for sym in TRACE_SYMBOLS:
        print(f"Get {sym} 3m")
        klines_3m[sym] = fetch_klines(sym, "3m", start_ms, end_ms)
        print(f"Get {sym} 1h")
        klines_1h[sym] = fetch_klines(sym, "1h", start_ms, end_ms)
        print(f"Get {sym} 4h")
        klines_4h[sym] = fetch_klines(sym, "4h", start_ms, end_ms)

    btc_1h = [
        k
        for k in klines_1h["BTCUSDT"]
        if k.open_time >= to_millis(BACKTEST_START) and k.open_time < end_ms
    ]
    if len(btc_1h) < 2:
        print("Not enough 1h data.")
        conn.close()
        return

    account = Account(wallet_balance=INITIAL_EQUITY)
    equity_curve = []

    # 🔸決定要跳過前面幾根 1h bar（warm-up 區間，不做決策）
    WARMUP_HOURS = 24 * 7  # 例如先跳過一個禮拜
    start_idx = min(WARMUP_HOURS, len(btc_1h) - 2)

    # app_start_time 用實際開始決策那一根
    app_start_time_ms = btc_1h[start_idx].open_time
    initial_equity = INITIAL_EQUITY

    print("=== Starting backtest ===")
    pbar = tqdm(
        range(start_idx, len(btc_1h) - 1, SKIP_HOURS),
        desc="Backtest 1h bars",
    )

    for i in pbar:
        bar = btc_1h[i]
        next_bar = btc_1h[i + 1]

        decision_time_ms = bar.open_time + 60 * 60 * 1000 - 1
        fill_time_ms = next_bar.open_time

        # 建 prompt
        prompt, prices_at_decision, stretched_vs_atr_at_decision = build_full_prompt(
            "BTCUSDT",
            account,
            klines_3m,
            klines_1h,
            klines_4h,
            decision_time_ms,
            app_start_time_ms,
        )

        try:
            decision = call_llm(prompt)
        except Exception as e:
            ts = datetime.fromtimestamp(decision_time_ms / 1000, tz=timezone.utc)
            print(f"[{ts}] LLM error: {e}")
            continue

        # ======= 下單 / 平倉邏輯 =======
        if decision.should_trade and decision.symbol and decision.is_long is not None:
            sym = decision.symbol
            is_long = decision.is_long
            reduce_only = bool(decision.reduce_only)
            size_tier = normalize_size_tier(decision.size_tier, reduce_only)

            # Using only_closed to ensure no lookahead bias for fill_price logic
            k3 = only_closed(klines_3m[sym], INTERVAL_MS["3m"], fill_time_ms)
            if not k3:
                continue
            fill_price = k3[-1].close

            prices_now = {}
            for s in TRACE_SYMBOLS:
                k3s = only_closed(klines_3m[s], INTERVAL_MS["3m"], fill_time_ms)
                if k3s:
                    prices_now[s] = k3s[-1].close

            eq_now_before = account.equity(prices_now)
            if eq_now_before <= 0:
                print("Equity <= 0, stop backtest")
                break

            margin_by_sym = account.margin_usage_by_symbol(prices_now)
            margin_by_dir = account.margin_usage_by_direction(prices_now)

            if reduce_only:
                if sym not in account.positions:
                    # 沒倉位可平，直接略過
                    pass
                else:
                    pos = account.positions[sym]
                    tier_frac = exit_frac_for_tier(size_tier)
                    qty_to_close = pos.qty * tier_frac
                    if qty_to_close > 0:
                        account.apply_exit(
                            sym,
                            is_long_offset=is_long,
                            qty=qty_to_close,
                            exit_price=fill_price,
                        )
            else:
                chase_zone = is_chase_zone(stretched_vs_atr_at_decision.get(sym, 0.0))
                margin_target = eq_now_before * margin_pct_for_entry_tier_with_chase(
                    size_tier, chase_zone
                )
                current_sym_margin = margin_by_sym.get(sym, 0.0)
                remaining_sym_cap = max(
                    0.0, eq_now_before * MAX_MARGIN_PER_SYMBOL - current_sym_margin
                )

                direction = "LONG" if is_long else "SHORT"
                current_dir_margin = margin_by_dir.get(direction, 0.0)
                remaining_dir_cap = max(
                    0.0, eq_now_before * MAX_MARGIN_PER_DIRECTION - current_dir_margin
                )

                effective_margin = min(
                    margin_target, remaining_sym_cap, remaining_dir_cap
                )
                if effective_margin > 0:
                    qty = effective_margin * LEVERAGE / fill_price
                    if qty > 0:
                        account.apply_entry(sym, is_long, qty, fill_price)

        # 記錄 equity & 更新 tqdm 顯示
        prices_at_fill: Dict[str, float] = {}
        for s in TRACE_SYMBOLS:
            k3s = only_closed(klines_3m[s], INTERVAL_MS["3m"], fill_time_ms)
            if k3s:
                prices_at_fill[s] = k3s[-1].close
        eq_now = account.equity(prices_at_fill)
        equity_curve.append((fill_time_ms, eq_now))

        # ✅ 寫入 SQLite：這一輪的 prompt / decision / 價格 / 倉位 / equity
        try:
            log_round_to_db(
                conn=conn,
                decision_time_ms=decision_time_ms,
                fill_time_ms=fill_time_ms,
                decision=decision,
                account=account,
                prices_at_decision=prices_at_decision,
                prices_at_fill=prices_at_fill,
                equity=eq_now,
                prompt=prompt,
            )
        except Exception as e:
            print(f"[DB LOG ERROR] {e}")

        pnl_pct = (eq_now / initial_equity - 1.0) * 100.0
        pbar.set_postfix(equity=f"{eq_now:,.2f}", pnl=f"{pnl_pct:+.2f}%")

        # 如果還想保留每 24 小時印一次的 log 也可以
        if (i + 1) % 24 == 0:
            ts_fill = datetime.fromtimestamp(fill_time_ms / 1000, tz=timezone.utc)
            print(f"[{ts_fill}] Equity={eq_now:.2f}  PnL={pnl_pct:+.2f}%")

    # 結果統計
    if not equity_curve:
        print("No trades / no equity records.")
        conn.close()
        return

    start_eq = equity_curve[0][1]
    end_eq = equity_curve[-1][1]
    total_return = (end_eq / start_eq) - 1.0
    num_days = (BACKTEST_END - BACKTEST_START).days
    years = num_days / 365.0
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else total_return

    print("======== Backtest Summary ========")
    print(f"Start Equity: {start_eq:.2f}")
    print(f"End   Equity: {end_eq:.2f}")
    print(f"Total Return: {total_return*100:.2f}%")
    print(f"Annualized : {annual_return*100:.2f}%")
    print("==================================")

    conn.close()


if __name__ == "__main__":
    backtest_one_year()
