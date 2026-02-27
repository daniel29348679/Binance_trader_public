#![allow(dead_code)]
mod discord;
mod ollama;
mod prelude;
use crate::discord::*;
use crate::ollama::*;
use crate::prelude::*;

static DISCORD_BOT: Lazy<Mutex<DiscordBot>> = Lazy::new(|| Mutex::new(DiscordBot::default()));

static APP_START_TIME: Lazy<DateTime<Utc>> = Lazy::new(|| Utc::now());

static CONFIG: Lazy<ConfigurationRestApi> = Lazy::new(|| {
    let api_key = std::env::var("BINANCE_API_KEY")
        .expect("Missing BINANCE_API_KEY environment variable");
    let api_secret = std::env::var("BINANCE_API_SECRET")
        .expect("Missing BINANCE_API_SECRET environment variable");

    let config = ConfigurationRestApi::builder()
        .api_key(api_key)
        .api_secret(api_secret)
        .timeout(60000)
        .keep_alive(false)
        .compression(true) // 是否允許壓缩 (gzip)
        .retries(3)
        .backoff(1000)
        .build()
        .expect("Failed to build configuration");

    config
});

static CLIENT: Lazy<RestApi> = Lazy::new(|| spot::SpotRestApi::testnet(CONFIG.clone()));
static FUTURES_CLIENT: Lazy<usds::rest_api::RestApi> =
    Lazy::new(|| usds::DerivativesTradingUsdsFuturesRestApi::testnet(CONFIG.clone()));

async fn create_client() -> RestApi {
    spot::SpotRestApi::testnet(CONFIG.clone())
}

async fn create_futures_client() -> usds::rest_api::RestApi {
    usds::DerivativesTradingUsdsFuturesRestApi::testnet(CONFIG.clone())
}

static BALANCE_CACHE: Lazy<tokio::sync::Mutex<HashMap<String, Vec<f64>>>> =
    Lazy::new(|| tokio::sync::Mutex::new(HashMap::new()));

static PRICE_CACHE: Lazy<tokio::sync::Mutex<HashMap<String, f64>>> =
    Lazy::new(|| tokio::sync::Mutex::new(HashMap::new()));

static TRACE_TARGETS: Lazy<Vec<String>> =
    Lazy::new(|| vec!["BTC".to_string(), "ETH".to_string(), "BNB".to_string()]);

/// 名目價值低於這個門檻，就視為「殘倉 dust」
const DUST_NOTIONAL_THRESHOLD: f64 = 5.0;

/// 🔹 Trailing stop 用的 ATR 乘數（趨勢 / 震盪）
const ATR_MULT_NORMAL_TREND: f64 = 2.5;
const ATR_MULT_CHOP: f64 = 1.0;

// atr * ATR_MULT = R
/// 🔹 R-based 硬停損（例如：-1.2 代表 -1.2R 時強制出場）
const HARD_STOP_R: f64 = -1.0;

#[derive(Debug, Clone)]
pub struct LotSizeInfo {
    pub min_qty: String,
    pub max_qty: String,
    pub step_size: String,
}
#[derive(Debug, Clone)]
pub struct PriceFilterInfo {
    pub min_price: String,
    pub max_price: String,
    pub tick_size: String,
}

// 🔹 全域快取（symbol -> LOT_SIZE）
pub static LOT_SIZE_CACHE: Lazy<tokio::sync::Mutex<HashMap<String, LotSizeInfo>>> =
    Lazy::new(|| tokio::sync::Mutex::new(HashMap::new()));

pub static PUBLIC_LOT_SIZE_CACHE: Lazy<tokio::sync::Mutex<HashMap<String, LotSizeInfo>>> =
    Lazy::new(|| tokio::sync::Mutex::new(HashMap::new()));

pub static FUTURES_LOT_SIZE_CACHE: Lazy<tokio::sync::Mutex<HashMap<String, LotSizeInfo>>> =
    Lazy::new(|| tokio::sync::Mutex::new(HashMap::new()));

pub static FUTURES_PUBLIC_LOT_SIZE_CACHE: Lazy<tokio::sync::Mutex<HashMap<String, LotSizeInfo>>> =
    Lazy::new(|| tokio::sync::Mutex::new(HashMap::new()));

pub static PRICE_FILTER_CACHE: Lazy<tokio::sync::Mutex<HashMap<String, PriceFilterInfo>>> =
    Lazy::new(|| tokio::sync::Mutex::new(HashMap::new()));

pub static FUTURES_PRICE_FILTER_CACHE: Lazy<tokio::sync::Mutex<HashMap<String, PriceFilterInfo>>> =
    Lazy::new(|| tokio::sync::Mutex::new(HashMap::new()));

#[derive(Debug, Clone, Default)]
pub struct FuturesPositionInfo {
    pub symbol: String,
    pub qty: f64,            // positionAmt
    pub entry_price: f64,    // entryPrice
    pub mark_price: f64,     // markPrice
    pub unrealized_pnl: f64, // unRealizedProfit
    pub side: String,        // "LONG" / "SHORT"
    pub notional: f64,       // |qty| * mark_price
}

#[derive(Debug, Clone, Default)]
pub struct FuturesWalletUsdt {
    pub asset: String,  // 應為 "USDT"
    pub balance: f64,   // balance
    pub available: f64, // available
}

pub static FUTURES_POSITIONS_CACHE: Lazy<tokio::sync::Mutex<HashMap<String, FuturesPositionInfo>>> =
    Lazy::new(|| tokio::sync::Mutex::new(HashMap::new()));

pub static FUTURES_USDT_WALLET_CACHE: Lazy<tokio::sync::Mutex<FuturesWalletUsdt>> =
    Lazy::new(|| tokio::sync::Mutex::new(FuturesWalletUsdt::default()));

#[derive(Debug, Clone, Default)]
pub struct TrailingState {
    pub symbol: String,
    pub is_long: bool,
    pub entry_price: f64,
    pub initial_stop: f64, // 用 ATR 算出來的「理論初始 SL 價」
    pub atr14_1h: f64,     // 建立風險單位用
    pub peak_r: f64,       // 目前為止達到的最大 R
    pub locked_r: f64,     // 已經「鎖定」的最小獲利 R（例如 0.5R, 2R）
    pub r_cur_3m: f64,     // ✅ 最近一次用 3m close 算出的當前 R 值
}

pub static TRAILING_STATE_CACHE: Lazy<tokio::sync::Mutex<HashMap<String, TrailingState>>> =
    Lazy::new(|| tokio::sync::Mutex::new(HashMap::new()));

/// 簡單的 regime 標記：正常 / CHOP
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegimeState {
    NormalOrTrend,
    Chop,
}

pub static REGIME_STATE_CACHE: Lazy<tokio::sync::Mutex<HashMap<String, RegimeState>>> =
    Lazy::new(|| tokio::sync::Mutex::new(HashMap::new()));

#[derive(Debug, Clone, Copy)]
pub enum PositionSizeTier {
    Small,
    Reduced,
    Full,
}

impl PositionSizeTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            PositionSizeTier::Small => "SMALL",
            PositionSizeTier::Reduced => "REDUCED",
            PositionSizeTier::Full => "FULL",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("SMALL") {
            Some(PositionSizeTier::Small)
        } else if s.eq_ignore_ascii_case("REDUCED") {
            Some(PositionSizeTier::Reduced)
        } else if s.eq_ignore_ascii_case("FULL") {
            Some(PositionSizeTier::Full)
        } else {
            None
        }
    }
}

// symbol -> 持倉等級（FULL / REDUCED / SMALL）
pub static POSITION_TIER_CACHE: Lazy<tokio::sync::Mutex<HashMap<String, PositionSizeTier>>> =
    Lazy::new(|| tokio::sync::Mutex::new(HashMap::new()));

async fn get_prices(target: Vec<String>) -> Result<Vec<(String, f64)>> {
    let client = create_client().await;
    let params = spot::rest_api::TickerPriceParams::builder()
        .symbols(target)
        .build()?;
    let response = client.ticker_price(params).await?;

    let data = response.data().await?;
    match data {
        TickerPriceResponse2(list) => {
            let mut res = vec![];
            for item in list {
                if let (Some(symbol), Some(price_str)) = (item.symbol, item.price) {
                    let price: f64 = price_str.parse().unwrap_or(0.0);
                    res.push((symbol, price));
                }
            }
            if res.is_empty() {
                Err(anyhow::anyhow!("Symbol not found in the list"))
            } else {
                Ok(res)
            }
        }
        _ => Err(anyhow::anyhow!("Unexpected response format")),
    }
}

async fn get_price(target: &str) -> Result<f64> {
    let client = create_client().await;
    let params = spot::rest_api::TickerPriceParams::builder()
        .symbol(target.to_string())
        .build()?;
    let response = client.ticker_price(params).await?;

    let data = response.data().await?;
    match data {
        TickerPriceResponse1(inner) => Ok(inner
            .price
            .expect("Cannot cover value to f64")
            .parse::<f64>()?),
        TickerPriceResponse2(list) => {
            for item in list {
                if item.symbol.unwrap() == target {
                    return Ok(item
                        .price
                        .expect("Cannot convert price to f64")
                        .parse::<f64>()?);
                }
            }
            Err(anyhow::anyhow!("Symbol not found in the list"))
        }
        _ => Err(anyhow::anyhow!("Unexpected response format")),
    }
}
async fn get_balance() -> Result<f64> {
    let balance_cache = BALANCE_CACHE.lock().await;
    let price_cache = PRICE_CACHE.lock().await;
    let mut total_balance = 0.0;
    for tar in TRACE_TARGETS.iter() {
        if let Some(amounts) = balance_cache.get(tar) {
            if let Some(price) = price_cache.get(tar) {
                total_balance += (amounts[0] + amounts[1]) * price;
            }
        }
    }
    Ok(total_balance)
}

async fn renew_balance_cache() -> Result<()> {
    spawn(async {
        let mut interval = tokio::time::interval(Duration::from_secs(1));
        loop {
            interval.tick().await;
            let client = create_client().await;
            let params = GetAccountParams::builder().build()?;
            let resp = client.get_account(params).await?;
            let account = resp.data().await?;

            if let Some(balances) = account.balances {
                let mut cache = BALANCE_CACHE.lock().await;
                for balance in balances {
                    let asset = balance.asset.unwrap_or_default();
                    let free: f64 = balance
                        .free
                        .unwrap_or_else(|| "0".to_string())
                        .parse()
                        .unwrap_or(0.0);
                    let locked: f64 = balance
                        .locked
                        .unwrap_or_else(|| "0".to_string())
                        .parse()
                        .unwrap_or(0.0);
                    cache.insert(asset, vec![free, locked]);
                }
            }
        }
        #[allow(unreachable_code)]
        Ok::<(), anyhow::Error>(())
    });
    Ok(())
}

async fn renew_price_cache_loop() -> Result<()> {
    spawn(async {
        let mut first_time = true;
        loop {
            match renew_price_cache().await {
                Ok(_) => {
                    if first_time {
                        info!("✅ Successfully initialized price cache.");
                        first_time = false;
                    }
                    tokio::time::sleep(Duration::from_secs(10)).await;
                }
                Err(e) => {
                    error!("⚠️ Error updating price cache: {}", e);
                    first_time = true;
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }
            }
        }
        #[allow(unreachable_code)]
        Ok::<(), anyhow::Error>(())
    });
    Ok(())
}

async fn renew_price_cache() -> Result<()> {
    let targets = TRACE_TARGETS
        .clone()
        .iter()
        .map(|s| format!("{}USDT", s))
        .collect();

    let mut price_cache = PRICE_CACHE.lock().await;
    for (item, price) in get_prices(targets).await? {
        let symbol = item.trim_end_matches("USDT").to_string();
        price_cache.insert(symbol, price);
    }
    Ok(())
}

pub async fn renew_lot_size_cache_loop() -> Result<()> {
    tokio::spawn(async move {
        let mut first_time = true;
        loop {
            match renew_lot_size_cache().await {
                Ok(_) => {
                    if first_time {
                        info!("✅ Successfully initialized lot size and price filter caches.");
                        first_time = false;
                    }
                    tokio::time::sleep(Duration::from_secs(600)).await; // 每分鐘更新一次
                }
                Err(e) => {
                    error!("⚠️ Error updating lot size cache: {}", e);
                    first_time = true;
                    // tokio::time::sleep(Duration::from_secs(1)).await; // 失敗時 1 分鐘後重試
                }
            }
        }
    });
    Ok(())
}

async fn renew_lot_size_cache() -> Result<()> {
    let spot_client = create_client().await;
    let response = spot_client
        .exchange_info(ExchangeInfoParams::builder().build().unwrap())
        .await;
    if let Ok(resp) = response {
        if let Ok(exchange_info) = resp.data().await {
            if let Some(symbols) = exchange_info.symbols {
                // LOT_SIZE / MARKET_LOT_SIZE：你原本的
                let mut lot = LOT_SIZE_CACHE.lock().await;
                lot.clear();
                let mut mlot = PUBLIC_LOT_SIZE_CACHE.lock().await;
                mlot.clear();

                // ✅ PRICE_FILTER：新增
                let mut pricef = PRICE_FILTER_CACHE.lock().await;
                pricef.clear();

                for s in symbols {
                    if let Some(filters) = s.filters {
                        for f in filters {
                            match f {
                                // 你原本的兩個
                                binance_sdk::spot::rest_api::SymbolFilters::LotSize(flt) => {
                                    lot.insert(
                                        s.symbol.clone().unwrap_or_default(),
                                        LotSizeInfo {
                                            min_qty: flt.min_qty.unwrap_or("0".to_string()),
                                            max_qty: flt.max_qty.unwrap_or("0".to_string()),
                                            step_size: flt.step_size.unwrap_or("0".to_string()),
                                        },
                                    );
                                }
                                binance_sdk::spot::rest_api::SymbolFilters::MarketLotSize(flt) => {
                                    mlot.insert(
                                        s.symbol.clone().unwrap_or_default(),
                                        LotSizeInfo {
                                            min_qty: flt.min_qty.unwrap_or("0".to_string()),
                                            max_qty: flt.max_qty.unwrap_or("0".to_string()),
                                            step_size: flt.step_size.unwrap_or("0".to_string()),
                                        },
                                    );
                                }
                                // ✅ Spot 的 PRICE_FILTER
                                binance_sdk::spot::rest_api::SymbolFilters::PriceFilter(flt) => {
                                    pricef.insert(
                                        s.symbol.clone().unwrap_or_default(),
                                        PriceFilterInfo {
                                            min_price: flt.min_price.unwrap_or("0".to_string()),
                                            max_price: flt.max_price.unwrap_or("0".to_string()),
                                            tick_size: flt.tick_size.unwrap_or("0".to_string()),
                                        },
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
                drop(lot);
                drop(mlot);
                drop(pricef);
            }
        }
    }

    // =====================
    // 2️⃣ Futures (USDT-M 永續)
    // =====================
    let fut_client = create_futures_client().await;
    let fut_response = fut_client.exchange_information().await;
    if let Ok(resp) = fut_response {
        if let Ok(exchange_info) = resp.data().await {
            if let Some(symbols) = exchange_info.symbols {
                // LOT_SIZE / MARKET_LOT_SIZE：你原本的
                let mut lot = FUTURES_LOT_SIZE_CACHE.lock().await;
                lot.clear();
                let mut mlot = FUTURES_PUBLIC_LOT_SIZE_CACHE.lock().await;
                mlot.clear();

                // ✅ Futures 的 PRICE_FILTER：新增
                let mut pricef = FUTURES_PRICE_FILTER_CACHE.lock().await;
                pricef.clear();

                for s in symbols {
                    if let Some(filters) = s.filters {
                        for f in filters {
                            match f.filter_type.clone().unwrap_or_default().as_str() {
                                "LOT_SIZE" => {
                                    lot.insert(
                                        s.symbol.clone().unwrap_or_default(),
                                        LotSizeInfo {
                                            min_qty: f.min_qty.clone().unwrap_or("0".to_string()),
                                            max_qty: f.max_qty.clone().unwrap_or("0".to_string()),
                                            step_size: f
                                                .step_size
                                                .clone()
                                                .unwrap_or("0".to_string()),
                                        },
                                    );
                                }
                                "MARKET_LOT_SIZE" => {
                                    mlot.insert(
                                        s.symbol.clone().unwrap_or_default(),
                                        LotSizeInfo {
                                            min_qty: f.min_qty.clone().unwrap_or("0".to_string()),
                                            max_qty: f.max_qty.clone().unwrap_or("0".to_string()),
                                            step_size: f
                                                .step_size
                                                .clone()
                                                .unwrap_or("0".to_string()),
                                        },
                                    );
                                }
                                // ✅ Futures 的 PRICE_FILTER
                                "PRICE_FILTER" => {
                                    pricef.insert(
                                        s.symbol.clone().unwrap_or_default(),
                                        PriceFilterInfo {
                                            min_price: f
                                                .min_price
                                                .clone()
                                                .unwrap_or("0".to_string()),
                                            max_price: f
                                                .max_price
                                                .clone()
                                                .unwrap_or("0".to_string()),
                                            tick_size: f
                                                .tick_size
                                                .clone()
                                                .unwrap_or("0".to_string()),
                                        },
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
                drop(lot);
                drop(mlot);
                drop(pricef);
            }
        }
    }
    Ok(())
}

pub async fn quantize(origin_amount: f32, step_size: &str) -> Result<Decimal> {
    use rust_decimal::Decimal;
    use std::str::FromStr;

    let mut amount = Decimal::from_str(&format!("{:.8}", origin_amount)).unwrap_or(Decimal::ZERO);
    let step_decimal = Decimal::from_str(step_size).unwrap_or(Decimal::ZERO);

    if step_decimal.is_zero() {
        anyhow::bail!("步進值不能為 0");
    }

    amount = (amount / step_decimal).floor() * step_decimal;
    Ok(amount)
}

pub async fn market_sell(symbol: &str, origin_amount: f32) -> Result<()> {
    if origin_amount <= 0.0 {
        anyhow::bail!("數量必須大於 0");
    }

    let sym = symbol.to_uppercase();

    // 先用 MARKET_LOT_SIZE（PUBLIC_LOT_SIZE_CACHE），沒有就回退 LOT_SIZE_CACHE
    let (mut min, mut max, mut step) = {
        if let Some(info) = PUBLIC_LOT_SIZE_CACHE.lock().await.get(&sym) {
            (
                info.min_qty.clone(),
                info.max_qty.clone(),
                info.step_size.clone(),
            )
        } else if let Some(info) = LOT_SIZE_CACHE.lock().await.get(&sym) {
            (
                info.min_qty.clone(),
                info.max_qty.clone(),
                info.step_size.clone(),
            )
        } else {
            anyhow::bail!("無法取得 {} 的 MARKET_LOT_SIZE / LOT_SIZE", sym);
        }
    };

    if min.parse::<f32>().unwrap() == 0.0 && step.parse::<f32>().unwrap() == 0.0 {
        (min, max, step) = {
            if let Some(info) = LOT_SIZE_CACHE.lock().await.get(&sym) {
                (
                    info.min_qty.clone(),
                    info.max_qty.clone(),
                    info.step_size.clone(),
                )
            } else {
                anyhow::bail!("無法取得 {} 的 LOT_SIZE", sym);
            }
        };
    }

    let mut amount = Decimal::from_str(&format!("{:.8}", origin_amount)).unwrap_or(Decimal::ZERO);
    let min_decimal = Decimal::from_str(&min).unwrap_or(Decimal::ZERO);
    let max_decimal = Decimal::from_str(&max).unwrap_or(Decimal::ZERO);
    let step_decimal = Decimal::from_str(&step).unwrap_or(Decimal::ZERO);

    if amount < min_decimal {
        anyhow::bail!("賣出數量 {:.8} 小於最小值 {:.8}", origin_amount, min);
    }
    if amount > max_decimal {
        anyhow::bail!("賣出數量 {:.8} 大於最大值 {:.8}", origin_amount, max);
    }
    if step_decimal == Decimal::ZERO {
        anyhow::bail!("步進值不能為 0");
    }

    amount = (amount / step_decimal).floor() * step_decimal;

    let params = NewOrderParams::builder(
        sym.clone(),
        NewOrderSideEnum::Sell,
        NewOrderTypeEnum::Market,
    )
    .quantity(amount) // 用字串避免精度問題
    .build()?; // builder -> Result

    let client = create_client().await;
    let res = client.new_order(params).await?;
    let _data = res.data().await?;
    println!("✅ 市價賣出成功 ({}): 量化={}", sym, amount);
    // println!("回傳: {:?}", data);
    Ok(())
}

async fn reset_all_to_usdt() -> Result<()> {
    let balance_cache = BALANCE_CACHE.lock().await;
    let _price_cache = PRICE_CACHE.lock().await;

    for tar in TRACE_TARGETS.iter() {
        if let Some(amounts) = balance_cache.get(tar) {
            let total_amount = amounts[0] + amounts[1];
            if total_amount > 0.0001 {
                market_sell(&format!("{}USDT", tar), total_amount as f32).await?;
                tokio::time::sleep(Duration::from_millis(100)).await; // 避免下單過快
            }
        }
    }
    Ok(())
}

async fn print_all_balances() -> Result<()> {
    let balance_cache = BALANCE_CACHE.lock().await;
    let price_cache = PRICE_CACHE.lock().await;
    let _target_cache = TRACE_TARGETS.clone();

    let mut total_value = 0.0;

    for tar in TRACE_TARGETS.iter() {
        if let Some(amounts) = balance_cache.get(tar) {
            let total_amount = amounts[0] + amounts[1];
            let price = price_cache.get(tar).cloned().unwrap_or(0.0);
            let value_in_usdt = total_amount * price;
            println!(
                "{}: Free = {:.8}, Locked = {:.8}, Total = {:.8}, Price(USDT) = {:.4}, Value(USDT) = {:.4}",
                tar, amounts[0], amounts[1], total_amount, price, value_in_usdt
            );
            total_value += value_in_usdt;
        }
    }
    println!(
        "USDT: Free = {:.8}, Locked = {:.8}, Total = {:.8}\nTotal Balance(USDT): {:.4}\n",
        balance_cache.get("USDT").map_or(0.0, |a| a[0]),
        balance_cache.get("USDT").map_or(0.0, |a| a[1]),
        balance_cache.get("USDT").map_or(0.0, |a| a[0] + a[1]),
        total_value + balance_cache.get("USDT").map_or(0.0, |a| a[0] + a[1])
    );

    Ok(())
}

pub async fn futures_market_entry_with_tpsl(
    symbol: &str,
    is_long: bool,
    origin_amount: f32,
    tp_pct: f32,
    sl_pct: f32,
) -> Result<()> {
    use binance_sdk::derivatives_trading_usds_futures as usds;
    use rust_decimal::Decimal;
    use std::str::FromStr;
    use usds::rest_api::{
        NewOrderParams as FuturesNewOrderParams,
        NewOrderSideEnum as FuturesNewOrderSideEnum,
        NewOrderWorkingTypeEnum as FuturesNewOrderWorkingTypeEnum,
        // NewOrderTypeEnum as FuturesNewOrderTypeEnum, WorkingTypeEnum,
    };

    if origin_amount <= 0.0 {
        anyhow::bail!("數量必須大於 0");
    }
    if tp_pct <= 0.0 || sl_pct <= 0.0 {
        anyhow::bail!("tp_pct / sl_pct 必須大於 0");
    }

    let sym = symbol.to_uppercase();

    // 先用 MARKET_LOT_SIZE（FUTURES_PUBLIC_LOT_SIZE_CACHE），沒有就回退 FUTURES_LOT_SIZE_CACHE
    let (mut min, mut max, mut step) = {
        if let Some(info) = FUTURES_PUBLIC_LOT_SIZE_CACHE.lock().await.get(&sym) {
            (
                info.min_qty.clone(),
                info.max_qty.clone(),
                info.step_size.clone(),
            )
        } else if let Some(info) = FUTURES_LOT_SIZE_CACHE.lock().await.get(&sym) {
            (
                info.min_qty.clone(),
                info.max_qty.clone(),
                info.step_size.clone(),
            )
        } else {
            anyhow::bail!("無法取得 {} 的 MARKET_LOT_SIZE / LOT_SIZE（Futures）", sym);
        }
    };

    // 如果 public lot size（市價）抓到 0/0，就回退 LOT_SIZE
    if min.parse::<f32>().unwrap_or(0.0) == 0.0 && step.parse::<f32>().unwrap_or(0.0) == 0.0 {
        (min, max, step) = {
            if let Some(info) = FUTURES_LOT_SIZE_CACHE.lock().await.get(&sym) {
                (
                    info.min_qty.clone(),
                    info.max_qty.clone(),
                    info.step_size.clone(),
                )
            } else {
                anyhow::bail!("無法取得 {} 的 LOT_SIZE（Futures）", sym);
            }
        };
    }

    // 數量與步進檢查/量化（同你現貨版本）
    let mut amount = Decimal::from_str(&format!("{:.8}", origin_amount)).unwrap_or(Decimal::ZERO);
    let min_decimal = Decimal::from_str(&min).unwrap_or(Decimal::ZERO);
    let max_decimal = Decimal::from_str(&max).unwrap_or(Decimal::ZERO);
    let step_decimal = Decimal::from_str(&step).unwrap_or(Decimal::ZERO);

    if amount < min_decimal {
        anyhow::bail!("下單數量 {:.8} 小於最小值 {:.8}", origin_amount, min);
    }
    if !max_decimal.is_zero() && amount > max_decimal {
        anyhow::bail!("下單數量 {:.8} 大於最大值 {:.8}", origin_amount, max);
    }
    if step_decimal.is_zero() {
        anyhow::bail!("步進值不能為 0");
    }

    amount = (amount / step_decimal).floor() * step_decimal;

    // 取得價格作為 TP/SL 基準（你可改成期貨 mark price 端點；此處沿用你的 get_price）
    let px =
        Decimal::from_f64(get_price(&sym).await?).ok_or_else(|| anyhow::anyhow!("無法取得價格"))?;

    let price_step = {
        let price_filter_cache = FUTURES_PRICE_FILTER_CACHE.lock().await;
        if let Some(info) = price_filter_cache.get(&sym) {
            info.tick_size.clone()
        } else {
            anyhow::bail!("無法取得 {} 的 PRICE_FILTER（Futures）", sym);
        }
    };

    // 計算 TP/SL 觸發價（% 以 0.02 表 2%）
    let (tp_price, sl_price) = if is_long {
        (
            px * (Decimal::ONE + Decimal::from_f64(tp_pct as f64).unwrap()),
            px * (Decimal::ONE - Decimal::from_f64(sl_pct as f64).unwrap()),
        )
    } else {
        (
            px * (Decimal::ONE - Decimal::from_f64(tp_pct as f64).unwrap()),
            px * (Decimal::ONE + Decimal::from_f64(sl_pct as f64).unwrap()),
        )
    };

    let tp_price = quantize(
        tp_price.to_string().parse::<f32>()?,
        &price_step.to_string(),
    )
    .await?;
    let sl_price = quantize(
        sl_price.to_string().parse::<f32>()?,
        &price_step.to_string(),
    )
    .await?;

    let uid = &uuid::Uuid::new_v4().to_string()[..12]; // 12字元就夠了
    let cid_open = format!("o_{}_{}", &sym, uid); // 例：o_BTCUSDT_ab12cd34ef56
    let cid_tp = format!("tp_{}_{}", &sym, uid);
    let cid_sl = format!("sl_{}_{}", &sym, uid);

    // 1) 市價開倉
    let open_side = if is_long {
        FuturesNewOrderSideEnum::Buy
    } else {
        FuturesNewOrderSideEnum::Sell
    };
    let open_params = FuturesNewOrderParams::builder(sym.clone(), open_side, "MARKET".to_string())
        .quantity(amount)
        .new_client_order_id(cid_open)
        .build()?; // builder -> Result
    let client = create_futures_client().await;
    let res_open = client.new_order(open_params).await?;
    let _data_open = res_open.data().await?;
    println!(
        "✅ 期貨市價開倉成功 ({}): 方向={}, 量化={}",
        sym,
        if is_long { "做多" } else { "做空" },
        amount
    );

    // 2) 掛停利（TAKE_PROFIT_MARKET；closePosition+reduceOnly）
    let tp_side = if is_long {
        FuturesNewOrderSideEnum::Sell
    } else {
        FuturesNewOrderSideEnum::Buy
    };
    let tp_params =
        FuturesNewOrderParams::builder(sym.clone(), tp_side, "TAKE_PROFIT_MARKET".to_string())
            .quantity(amount) // 用字串避免精度問題
            .stop_price(tp_price)
            .working_type(FuturesNewOrderWorkingTypeEnum::ContractPrice)
            .new_client_order_id(cid_tp) // 建議自訂，用來和 SL 成對
            .build()?;
    let res_tp = client.new_order(tp_params).await?;
    let _data_tp = res_tp.data().await?;
    println!("✅ 掛 TP 成功: {} @ {}", sym, tp_price);

    // 3) 掛停損（STOP_MARKET；closePosition+reduceOnly）
    let sl_side = if is_long {
        FuturesNewOrderSideEnum::Sell
    } else {
        FuturesNewOrderSideEnum::Buy
    };
    let sl_params = FuturesNewOrderParams::builder(sym.clone(), sl_side, "STOP_MARKET".to_string())
        .quantity(amount) // 用字串避免精度問題
        .stop_price(sl_price) // 觸發價
        .working_type(FuturesNewOrderWorkingTypeEnum::ContractPrice) // 或 Mark/Last，看你的風控需求
        .new_client_order_id(cid_sl) // 建議自訂，用來和 TP 成對
        .build()?;
    let res_sl = client.new_order(sl_params).await?;
    let _data_sl = res_sl.data().await?;
    println!("✅ 掛 SL 成功: {} @ {}", sym, sl_price);

    Ok(())
}

pub async fn futures_market_entry_10x(
    symbol: &str,
    is_long: bool,
    origin_amount: f32,
    reduce_only: bool,
) -> Result<()> {
    if origin_amount <= 0.0 {
        anyhow::bail!("數量必須大於 0");
    }

    let sym = symbol.to_uppercase();
    let trade = create_futures_client().await;

    // ---- 1) 先把該 symbol 槓桿設為 10 倍（若已是 10x，交易所會直接覆蓋）----
    // 註：不同 SDK 方法名/參數型別可能略有差異，若編譯不過，請把此段改成你 SDK 對應的方法。
    let set_lev_params = ChangeInitialLeverageParams::builder(sym.clone(), 10).build()?;
    let _ = trade.change_initial_leverage(set_lev_params).await?;

    // ---- 2) 取得 LOT_SIZE（優先用 MARKET_LOT_SIZE）並量化下單數量 ----
    let (mut min, mut max, mut step) = {
        if let Some(info) = FUTURES_PUBLIC_LOT_SIZE_CACHE.lock().await.get(&sym) {
            (
                info.min_qty.clone(),
                info.max_qty.clone(),
                info.step_size.clone(),
            )
        } else if let Some(info) = FUTURES_LOT_SIZE_CACHE.lock().await.get(&sym) {
            (
                info.min_qty.clone(),
                info.max_qty.clone(),
                info.step_size.clone(),
            )
        } else {
            anyhow::bail!("無法取得 {} 的 MARKET_LOT_SIZE / LOT_SIZE（Futures）", sym);
        }
    };
    if min.parse::<f32>().unwrap_or(0.0) == 0.0 && step.parse::<f32>().unwrap_or(0.0) == 0.0 {
        (min, max, step) = {
            if let Some(info) = FUTURES_LOT_SIZE_CACHE.lock().await.get(&sym) {
                (
                    info.min_qty.clone(),
                    info.max_qty.clone(),
                    info.step_size.clone(),
                )
            } else {
                anyhow::bail!("無法取得 {} 的 LOT_SIZE（Futures）", sym);
            }
        };
    }

    let mut amount = Decimal::from_str(&format!("{:.8}", origin_amount)).unwrap_or(Decimal::ZERO);
    let min_decimal = Decimal::from_str(&min).unwrap_or(Decimal::ZERO);
    let max_decimal = Decimal::from_str(&max).unwrap_or(Decimal::ZERO);
    let step_decimal = Decimal::from_str(&step).unwrap_or(Decimal::ZERO);

    if amount < min_decimal {
        // anyhow::bail!("下單數量 {:.8} 小於最小值 {:.8}", origin_amount, min);
        warn!(
            "⚠️ 警告: 下單數量 {:.8} 小於最小值，跳過下單。",
            origin_amount
        );
        return Ok(());
    }
    if !max_decimal.is_zero() && amount > max_decimal {
        anyhow::bail!("下單數量 {:.8} 大於最大值 {:.8}", origin_amount, max);
    }
    if step_decimal.is_zero() {
        anyhow::bail!("步進值不能為 0");
    }
    amount = (amount / step_decimal).floor() * step_decimal;

    // ---- 3) 送出市價單 ----
    let side = if is_long {
        FuturesNewOrderSideEnum::Buy
    } else {
        FuturesNewOrderSideEnum::Sell
    };

    let cid_open = format!("o_{}_{}", &sym, &uuid::Uuid::new_v4().to_string()[..12]);
    let params = FuturesNewOrderParams::builder(sym.clone(), side, "MARKET".to_string())
        .quantity(amount) // 用字串避免精度問題（你的 builder 已支援）
        .new_client_order_id(cid_open)
        .reduce_only(match reduce_only {
            true => "true".to_string(),
            false => "false".to_string(),
        })
        .recv_window(9999999)
        .build()?; // builder -> Result

    let res = trade.new_order(params).await?;
    let _data = res.data().await?;
    info!(
        "✅ 期貨市價開倉成功 ({}): 槓桿=10x, 方向={}, 量化={}, 只減倉={}",
        sym,
        if is_long { "做多" } else { "做空" },
        amount,
        reduce_only
    );

    Ok(())
}
pub async fn renew_futures_positions_and_usdt() -> anyhow::Result<()> {
    tokio::spawn(async move {
        loop {
            let client = create_futures_client().await;

            // ------------ (1) 更新期貨持倉 ------------
            // if let Ok(resp) = client.position_risk().await {
            if let Ok(resp) = client
                .position_information_v3(
                    usds::rest_api::PositionInformationV3Params::builder()
                        .build()
                        .unwrap(),
                )
                .await
            {
                if let Ok(list) = resp.data().await {
                    let mut map = HashMap::new();

                    for p in list {
                        // 下方欄位名稱依你的 binance_sdk 綁定為準，若不同請對應修改
                        let symbol = p.symbol.clone().unwrap_or_default();

                        let qty = p
                            .position_amt
                            .clone()
                            .unwrap_or_else(|| "0".to_string())
                            .parse::<f64>()
                            .unwrap_or(0.0);

                        // 只保存非零倉位
                        if qty.abs() < 1e-12 {
                            continue;
                        }

                        let entry_price = p
                            .entry_price
                            .clone()
                            .unwrap_or_else(|| "0".to_string())
                            .parse::<f64>()
                            .unwrap_or(0.0);

                        let mark_price = p
                            .mark_price
                            .clone()
                            .unwrap_or_else(|| "0".to_string())
                            .parse::<f64>()
                            .unwrap_or(0.0);

                        let unrealized_pnl = p
                            .un_realized_profit
                            .clone()
                            .unwrap_or_else(|| "0".to_string())
                            .parse::<f64>()
                            .unwrap_or(0.0);

                        // 方向：若有 positionSide（LONG/SHORT/BOTH）就用，否則以 qty 正負判斷
                        let side = if let Some(ps) = p.position_side.clone() {
                            match ps.as_str() {
                                "LONG" => "LONG".to_string(),
                                "SHORT" => "SHORT".to_string(),
                                _ => {
                                    if qty >= 0.0 {
                                        "LONG".to_string()
                                    } else {
                                        "SHORT".to_string()
                                    }
                                }
                            }
                        } else {
                            if qty >= 0.0 {
                                "LONG".to_string()
                            } else {
                                "SHORT".to_string()
                            }
                        };

                        let notional = mark_price * qty.abs();

                        map.insert(
                            symbol.clone(),
                            FuturesPositionInfo {
                                symbol,
                                qty,
                                entry_price,
                                mark_price,
                                unrealized_pnl,
                                side,
                                notional,
                            },
                        );
                    }

                    // 🔹 這裡先更新/建立 trailing 狀態
                    if let Err(e) = sync_trailing_states_with_positions(&map).await {
                        warn!("⚠️ sync_trailing_states_with_positions failed: {}", e);
                    }

                    let mut cache = FUTURES_POSITIONS_CACHE.lock().await;
                    *cache = map;
                    drop(cache);

                    // ✅ 每次更新完持倉之後，順手清理名目價值太小的殘倉
                    if let Err(e) = cleanup_dust_futures_positions(DUST_NOTIONAL_THRESHOLD).await {
                        warn!("[DUST_CLEANUP_LOOP_ERR] {}", e);
                    }
                }
            }

            // ------------ (2) 更新期貨 USDT 錢包 ------------
            if let Ok(resp) = client
                .futures_account_balance_v3(
                    usds::rest_api::FuturesAccountBalanceV3Params::builder()
                        .build()
                        .unwrap(),
                )
                .await
            {
                if let Ok(bal_list) = resp.data().await {
                    // 在 USDT-M 環境中抓 "USDT"
                    if let Some(b) = bal_list.into_iter().find(|b| {
                        b.asset
                            .clone()
                            .unwrap_or_default()
                            .eq_ignore_ascii_case("USDT")
                    }) {
                        let mut out = FuturesWalletUsdt::default();
                        out.asset = b.asset.unwrap_or_else(|| "USDT".to_string());

                        out.balance = b
                            .balance
                            .clone()
                            .unwrap_or_else(|| "0".to_string())
                            .parse::<f64>()
                            .unwrap_or(0.0);
                        out.available = b
                            .available_balance
                            .clone()
                            .unwrap_or_else(|| "0".to_string())
                            .parse::<f64>()
                            .unwrap_or(0.0);
                        let mut cache = FUTURES_USDT_WALLET_CACHE.lock().await;
                        *cache = out;
                    }
                }
            }
            tokio::time::sleep(Duration::from_secs(30)).await;
        }

        #[allow(unreachable_code)]
        Ok::<(), anyhow::Error>(())
    });

    Ok(())
}
pub async fn fetch_symbol_snapshot(symbol: &str) -> Result<String> {
    let symbol = symbol.to_uppercase();
    let base = symbol.strip_suffix("USDT").unwrap_or(&symbol).to_string();

    let http = Client::builder().build()?;

    // ---- Klines ----
    let kl_3m = fetch_klines(&http, &symbol, "3m", 400).await?; // intraday details
    let kl_1h = fetch_klines(&http, &symbol, "1h", 400).await?; // pullback-in-trend
    let kl_4h = fetch_klines(&http, &symbol, "4h", 200).await?; // regime filter (needs 200 for EMA200)

    if kl_3m.len() < 100 || kl_1h.len() < 100 || kl_4h.len() < 200 {
        return Err(anyhow!(
            "insufficient kline data (need: 3m>=100, 1h>=100, 4h>=200)"
        ));
    }

    // ---- Current price ----
    let current_price = kl_3m.last().unwrap().close;

    // ---- 3m indicators (kept for intraday texture) ----
    let (ema20_last_3m, ema20_series_3m) = ema_series(&kl_3m, 20)?;
    let (macd_last_3m, macd_series_3m) = macd_series(&kl_3m, 12, 26, 9)?;
    let rsi7_series_3m = rsi_series(&kl_3m, 7)?;
    let rsi14_series_3m = rsi_series(&kl_3m, 14)?;
    let rsi7_last_3m = *rsi7_series_3m.last().unwrap_or(&f64::NAN);

    // ---- OI & Funding ----
    let (oi_latest, oi_avg) = fetch_open_interest_avg(&http, &symbol).await?;
    let funding_rate = fetch_funding_rate(&http, &symbol).await?;

    // ---- 4h regime context ----
    let (ema200_4h, _) = ema_series(&kl_4h, 200)?;
    let (_macd_last_4h, _macd_series_4h) = macd_series(&kl_4h, 12, 26, 9)?;
    let atr3_4h = atr_last(&kl_4h, 3)?;
    let vol_current_4h = kl_4h.last().unwrap().volume;
    let vol_avg_4h = kl_4h.iter().map(|k| k.volume).sum::<f64>() / (kl_4h.len() as f64);
    let price_vs_ema200_4h = (current_price - ema200_4h) / ema200_4h;
    let (ema20_4h, ema20_series_4h) = ema_series(&kl_4h, 20)?;
    let (ema50_4h, ema50_series_4h) = ema_series(&kl_4h, 50)?;
    let (ema200_4h, _) = ema_series(&kl_4h, 200)?;
    let (macd_last_4h, macd_series_4h) = macd_series(&kl_4h, 12, 26, 9)?;
    let atr14_4h = atr_last(&kl_4h, 14)?;
    let ema20_prev_4h = *ema20_series_4h
        .get(ema20_series_4h.len() - 2)
        .unwrap_or(&f64::NAN);
    let ema50_prev_4h = *ema50_series_4h
        .get(ema50_series_4h.len() - 2)
        .unwrap_or(&f64::NAN);
    let macd_prev_4h = *macd_series_4h
        .get(macd_series_4h.len() - 2)
        .unwrap_or(&f64::NAN);

    let ema_gap_pct_4h = ((ema20_4h - ema50_4h) / ema50_4h).abs();
    let ema20_slope_4h = ema20_4h - ema20_prev_4h;
    let ema50_slope_4h = ema50_4h - ema50_prev_4h;
    let macd_slope_4h = macd_last_4h - macd_prev_4h;
    let dyn_gap_thresh = (0.25 * atr14_4h / current_price).max(0.0015);

    // ---- 1h pullback context ----
    let (ema20_1h, _) = ema_series(&kl_1h, 20)?;
    let (ema50_1h, _) = ema_series(&kl_1h, 50)?;
    let atr14_1h = atr_last(&kl_1h, 14)?;

    let dist_from_ema20_1h = (current_price - ema20_1h).abs();
    let dist_pct_ema20_1h = dist_from_ema20_1h / current_price;
    let stretched_vs_atr_1h = if atr14_1h > 0.0 {
        dist_from_ema20_1h / atr14_1h
    } else {
        f64::NAN
    };

    // 1H MACD / RSI，給 LLM 判斷 1H 動能
    let (_macd_last_1h, macd_series_1h) = macd_series(&kl_1h, 12, 26, 9)?;
    let rsi14_series_1h = rsi_series(&kl_1h, 14)?;
    let macd1h_last10 = tail10(&macd_series_1h);
    let rsi14_1h_last10 = tail10(&rsi14_series_1h);

    // ---- Format output ----
    let mut out = String::new();

    // Header
    writeln!(
        out,
        "\nALL OF THE PRICE OR SIGNAL DATA BELOW IS ORDERED: OLDEST → NEWEST"
    )?;
    writeln!(
        out,
        "\nTimeframes note: Unless stated otherwise, intraday series are 3-minute; 1h for pullback; 4h for regime."
    )?;

    // Availability flags so LLM won't claim missing data
    writeln!(out, "\nDATA_AVAILABILITY: 4h_ema200=OK, 1h_pullback=OK")?;

    // Section per symbol
    writeln!(out, "\nCURRENT MARKET STATE FOR {}", base.to_uppercase())?;
    writeln!(
        out,
        "ALL {} DATA\ncurrent_price = {}, current_ema20_3m = {}, current_macd_3m = {}, current_rsi7_3m = {}\n",
        base.to_uppercase(),
        fmt(current_price),
        fmt(ema20_last_3m),
        fmt(macd_last_3m),
        fmt(rsi7_last_3m)
    )?;

    // OI & funding
    writeln!(out, "Perps context (instrument you are trading):")?;
    writeln!(
        out,
        "Open Interest: Latest: {} Average: {}",
        fmt(oi_latest),
        fmt(oi_avg)
    )?;
    writeln!(out, "Funding Rate: {}\n", fmt(funding_rate))?;

    // Intraday 3m series arrays (last 10)
    let mid_series_3m: Vec<f64> = kl_3m
        .iter()
        .rev()
        .take(10)
        .map(|k| (k.high + k.low) / 2.0)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let ema20_last10 = tail10(&ema20_series_3m);
    let macd_last10 = tail10(&macd_series_3m);
    let rsi7_last10 = tail10(&rsi7_series_3m);
    let rsi14_last10 = tail10(&rsi14_series_3m);

    writeln!(out, "Intraday series (3m, oldest → latest):")?;
    writeln!(out, "Mid prices: {}", fmt_vec(&mid_series_3m))?;
    writeln!(out, "EMA20: {}", fmt_vec(&ema20_last10))?;
    writeln!(out, "MACD: {}", fmt_vec(&macd_last10))?;
    writeln!(out, "RSI(7): {}", fmt_vec(&rsi7_last10))?;
    writeln!(out, "RSI(14): {}\n", fmt_vec(&rsi14_last10))?;

    // 4h context arrays (last 10)
    let macd4h_last10 = tail10(&macd_series_4h);
    let rsi4h_last10 = tail10(&rsi_series(&kl_4h, 14)?);

    writeln!(out, "Regime context (4h):")?;
    writeln!(
        out,
        "EMA20: {} | EMA50: {} | EMA200: {}",
        fmt(ema20_4h),
        fmt(ema50_4h),
        fmt(ema200_4h)
    )?;
    writeln!(
        out,
        "Price vs EMA200: {} (fraction, >0 above / <0 below)",
        fmt(price_vs_ema200_4h)
    )?;
    writeln!(out, "ATR(3): {} | ATR(14): {}", fmt(atr3_4h), fmt(atr14_4h))?;
    writeln!(
        out,
        "Volume: current {} | avg {}",
        fmt(vol_current_4h),
        fmt(vol_avg_4h)
    )?;
    writeln!(out, "MACD (line): {}", fmt_vec(&macd4h_last10))?;
    writeln!(out, "RSI(14): {}\n", fmt_vec(&rsi4h_last10))?;
    writeln!(
        out,
        "Trend metrics (4h): ema_gap_pct={} | dyn_gap_thresh={} | macd_slope={} | ema20_slope={} | ema50_slope={}",
        fmt(ema_gap_pct_4h),
        fmt(dyn_gap_thresh),
        fmt(macd_slope_4h),
        fmt(ema20_slope_4h),
        fmt(ema50_slope_4h)
    )?;

    // 1h pullback & momentum context for entry quality
    writeln!(out, "Pullback & momentum context (1h):")?;
    writeln!(out, "EMA20: {} | EMA50: {}", fmt(ema20_1h), fmt(ema50_1h))?;
    writeln!(out, "ATR(14): {}", fmt(atr14_1h))?;
    writeln!(
        out,
        "Distance from EMA20: abs={} | pct={} | stretched_vs_ATR={}",
        fmt(dist_from_ema20_1h),
        fmt(dist_pct_ema20_1h),
        fmt(stretched_vs_atr_1h)
    )?;
    writeln!(out, "MACD(1h, line): {}", fmt_vec(&macd1h_last10))?;
    writeln!(out, "RSI(14, 1h): {}\n", fmt_vec(&rsi14_1h_last10))?;

    Ok(out)
}

// =========================
// Helpers & indicator utils
// =========================
#[derive(Debug, Clone, Deserialize)]
struct PremiumIndex {
    #[serde(rename = "lastFundingRate")]
    last_funding_rate: String,
}

#[derive(Debug, Clone)]
struct Kline {
    open_time: i64,
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
}

async fn fetch_klines(
    http: &Client,
    symbol: &str,
    interval: &str,
    limit: usize,
) -> Result<Vec<Kline>> {
    let url = format!(
        "https://fapi.binance.com/fapi/v1/klines?symbol={}&interval={}&limit={}",
        symbol, interval, limit
    );
    let v: serde_json::Value = http
        .get(&url)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let arr = v
        .as_array()
        .ok_or_else(|| anyhow!("unexpected klines format"))?;
    let mut out = Vec::with_capacity(arr.len());
    for row in arr {
        // Binance kline array layout
        let a = row.as_array().ok_or_else(|| anyhow!("kline row format"))?;
        let open_time = a[0].as_i64().unwrap();
        let open = a[1].as_str().unwrap().parse::<f64>()?;
        let high = a[2].as_str().unwrap().parse::<f64>()?;
        let low = a[3].as_str().unwrap().parse::<f64>()?;
        let close = a[4].as_str().unwrap().parse::<f64>()?;
        let volume = a[5].as_str().unwrap().parse::<f64>()?;
        out.push(Kline {
            open_time,
            open,
            high,
            low,
            close,
            volume,
        });
    }
    Ok(out)
}

async fn fetch_open_interest_avg(http: &Client, symbol: &str) -> Result<(f64, f64)> {
    // Latest OI
    let url_latest = format!(
        "https://fapi.binance.com/fapi/v1/openInterest?symbol={}",
        symbol
    );
    let v_latest: serde_json::Value = http
        .get(&url_latest)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let latest = v_latest["openInterest"]
        .as_str()
        .ok_or_else(|| anyhow!("oi latest missing"))?
        .parse::<f64>()?;

    // Short history (5m buckets) for a rough average
    let url_hist = format!(
        "https://fapi.binance.com/futures/data/openInterestHist?symbol={}&period=5m&limit=30",
        symbol
    );
    let hist: serde_json::Value = http
        .get(&url_hist)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let arr = hist.as_array().ok_or_else(|| anyhow!("oi hist format"))?;
    let mut vals = Vec::new();
    for r in arr.iter().rev().take(30) {
        // last 30 entries
        if let Some(s) = r.get("sumOpenInterest") {
            if let Some(st) = s.as_str() {
                if let Ok(x) = st.parse::<f64>() {
                    vals.push(x);
                }
            }
        }
        if let Some(s) = r.get("sumOpenInterestValue") {
            let _ = s;
        } // not used here
    }
    let avg = if vals.is_empty() {
        latest
    } else {
        vals.iter().copied().sum::<f64>() / (vals.len() as f64)
    };
    Ok((latest, avg))
}

async fn fetch_funding_rate(http: &Client, symbol: &str) -> Result<f64> {
    let url = format!(
        "https://fapi.binance.com/fapi/v1/premiumIndex?symbol={}",
        symbol
    );
    let p: PremiumIndex = http
        .get(&url)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    Ok(p.last_funding_rate.parse::<f64>()?)
}

fn ema_series(kl: &[Kline], period: usize) -> Result<(f64, Vec<f64>)> {
    let mut ema = ExponentialMovingAverage::new(period).map_err(|e| anyhow!("EMA: {e}"))?;
    let mut series = Vec::with_capacity(kl.len());
    for k in kl {
        let item = DataItem::builder()
            .close(k.close)
            .high(k.high)
            .low(k.low)
            .open(k.open)
            .volume(k.volume)
            .build()
            .unwrap();
        let v = ema.next(&item);
        series.push(v);
    }
    Ok((*series.last().unwrap(), series))
}

fn macd_series(
    kl: &[Kline],
    fast: usize,
    slow: usize,
    signal: usize,
) -> anyhow::Result<(f64, Vec<f64>)> {
    use ta::indicators::MovingAverageConvergenceDivergence as MACD;
    use ta::{DataItem, Next};

    let mut macd = MACD::new(fast, slow, signal).map_err(|e| anyhow::anyhow!("MACD: {e}"))?;
    let mut series: Vec<f64> = Vec::with_capacity(kl.len());

    for k in kl {
        let item = DataItem::builder()
            .open(k.open)
            .high(k.high)
            .low(k.low)
            .close(k.close)
            .volume(k.volume)
            .build()
            .unwrap();
        let v = macd.next(&item); // v: MACDOutput { macd, signal, histogram }
        series.push(v.macd); // 收集 MACD「線」的值
    }

    let last = *series
        .last()
        .ok_or_else(|| anyhow::anyhow!("empty klines for macd_series"))?;
    Ok((last, series))
}

fn rsi_series(kl: &[Kline], period: usize) -> Result<Vec<f64>> {
    let mut rsi = RelativeStrengthIndex::new(period).map_err(|e| anyhow!("RSI: {e}"))?;
    let mut series = Vec::with_capacity(kl.len());
    for k in kl {
        let item = DataItem::builder()
            .close(k.close)
            .high(k.high)
            .low(k.low)
            .open(k.open)
            .volume(k.volume)
            .build()
            .unwrap();
        let v = rsi.next(&item);
        series.push(v);
    }
    Ok(series)
}

fn atr_last(kl: &[Kline], period: usize) -> Result<f64> {
    let mut atr = AverageTrueRange::new(period).map_err(|e| anyhow!("ATR: {e}"))?;
    let mut last = f64::NAN;
    for k in kl {
        let item = DataItem::builder()
            .close(k.close)
            .high(k.high)
            .low(k.low)
            .open(k.open)
            .volume(k.volume)
            .build()
            .unwrap();
        last = atr.next(&item);
    }
    Ok(last)
}

/// 判斷此 symbol 是否處於「追擊區」
/// 條件：price 距 EMA20(1H) 的距離 > 2× ATR14(1H)
async fn is_chase_zone(symbol: &str) -> anyhow::Result<bool> {
    let sym = symbol.to_uppercase();
    let http = Client::builder().build()?;

    // 只需要 1h k 線
    let kl_1h = fetch_klines(&http, &sym, "1h", 200).await?;
    if kl_1h.len() < 100 {
        // 資料不夠就當作不是追擊
        return Ok(false);
    }

    let current_price = kl_1h.last().unwrap().close;
    let (ema20_1h, _) = ema_series(&kl_1h, 20)?;
    let atr14_1h = atr_last(&kl_1h, 14)?;

    if atr14_1h <= 0.0 {
        return Ok(false);
    }

    let dist_from_ema20 = (current_price - ema20_1h).abs();
    let stretched_vs_atr = dist_from_ema20 / atr14_1h;

    Ok(stretched_vs_atr > 2.0)
}

fn tail10(v: &Vec<f64>) -> Vec<f64> {
    v.iter()
        .rev()
        .take(10)
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

fn fmt(x: f64) -> String {
    if x.abs() >= 1000.0 {
        format!("{:.3}", x)
    } else if x.abs() >= 1.0 {
        format!("{:.6}", x)
    } else {
        format!("{:.6}", x)
    }
}

fn fmt_vec(v: &Vec<f64>) -> String {
    format!("[{}]", v.iter().map(|x| fmt(*x)).join(", "))
}

fn atr_series(kl: &[Kline], period: usize) -> Result<Vec<f64>> {
    let mut atr = AverageTrueRange::new(period).map_err(|e| anyhow!("ATR: {e}"))?;
    let mut series = Vec::with_capacity(kl.len());
    for k in kl {
        let item = DataItem::builder()
            .close(k.close)
            .high(k.high)
            .low(k.low)
            .open(k.open)
            .volume(k.volume)
            .build()
            .unwrap();
        let v = atr.next(&item);
        series.push(v);
    }
    Ok(series)
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    }
}

fn tail_n(v: &Vec<f64>, n: usize) -> Vec<f64> {
    v.iter()
        .rev()
        .take(n)
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

async fn detect_chop_regime(symbol: &str) -> anyhow::Result<RegimeState> {
    let sym = symbol.to_uppercase();
    let http = Client::builder().build()?;

    // Fetch 1H and 4H klines for ATR and MACD analysis
    let kl_1h = fetch_klines(&http, &sym, "1h", 200).await?;
    let kl_4h = fetch_klines(&http, &sym, "4h", 200).await?;

    if kl_1h.len() < 50 || kl_4h.len() < 50 {
        // 資料太少就當作正常 / 趨勢
        let regime = RegimeState::NormalOrTrend;
        {
            let mut cache = REGIME_STATE_CACHE.lock().await;
            cache.insert(sym.clone(), regime);
        }
        return Ok(regime);
    }

    // Calculate ATR series for 1H (last 50 bars)
    let atr_series_1h = atr_series(&kl_1h, 14)?;
    let recent_atr_1h = tail_n(&atr_series_1h, 50);

    // Calculate median ATR for baseline
    let median_atr = median(&recent_atr_1h);

    // Check for ATR spike (CHOP indicator): current ATR > 1.5x median
    let current_atr = *recent_atr_1h.last().unwrap();
    let atr_spike = current_atr > 1.5 * median_atr;

    // Calculate MACD for 4H to check for sign flips
    let (_, macd_line) = macd_series(&kl_4h, 12, 26, 9)?;
    let recent_macd = tail_n(&macd_line, 10);

    // Check for MACD sign flips in recent bars (whipsaw behavior)
    let mut sign_flips = 0;
    for i in 1..recent_macd.len() {
        let prev = recent_macd[i - 1];
        let curr = recent_macd[i];
        if (prev > 0.0 && curr < 0.0) || (prev < 0.0 && curr > 0.0) {
            sign_flips += 1;
        }
    }

    // CHOP regime if ATR spike AND multiple MACD sign flips
    let regime = if atr_spike && sign_flips >= 2 {
        RegimeState::Chop
    } else {
        RegimeState::NormalOrTrend
    };

    // ✅ 計算完，寫進全域快取（key 用大寫的 symbol，例如 BTCUSDT）
    {
        let mut cache = REGIME_STATE_CACHE.lock().await;
        cache.insert(sym.clone(), regime);
    }

    Ok(regime)
}

async fn gen_full_prompt(symbol_pair: &str) -> anyhow::Result<String> {
    let mut prompt = String::new();

    prompt.push_str("You are a professional crypto trading assistant.\n");
    prompt.push_str("Provide analysis and trading decisions based on the following market data.\n");
    prompt.push_str("ALL OF THE PRICE OR SIGNAL DATA BELOW IS ORDERED: OLDEST → NEWEST.\n");
    prompt.push_str("Your goal is to evaluate whether we should open a new trade this round.\n\n");
    prompt.push_str(&format!(
        "You are already running for {} Minutes.\n",
        (Utc::now() - *APP_START_TIME).num_minutes()
    ));

    // 🔹 明確告訴 LLM：這一輪只評估這個 symbol
    let sym_upper = symbol_pair.to_uppercase();
    prompt.push_str(&format!(
        "\nIn THIS round you are evaluating ONLY one symbol: {}.\n\
You must decide whether to trade this symbol or skip. Do NOT propose trades on any other symbol.\n\n",
        sym_upper
    ));

    // ---- Market snapshot：只抓這個 symbol 的資料 ----
    let snapshot = fetch_symbol_snapshot(symbol_pair).await?;
    prompt.push_str(&snapshot);
    prompt.push_str("\n----------------------------------------\n");

    // ---- ENGINE_REGIME_FLAGS ----
    let regime = match detect_chop_regime(symbol_pair).await {
        Ok(r) => r,
        Err(e) => {
            warn!("⚠️ 偵測 regime 失敗（當作正常處理）: {}", e);
            RegimeState::NormalOrTrend
        }
    };
    prompt.push_str("ENGINE_REGIME_FLAGS:\n");
    match regime {
        RegimeState::Chop => {
            prompt.push_str("- MARKET_REGIME: CHOP (high volatility, whipsaw conditions)\n");
            prompt.push_str("- RECOMMENDATION: Reduce position sizes, use tighter stops, avoid momentum trades\n");
        }
        RegimeState::NormalOrTrend => {
            prompt.push_str("- MARKET_REGIME: NORMAL/TREND (standard market conditions)\n");
            prompt.push_str("- RECOMMENDATION: Standard position sizing and risk management\n");
        }
    }
    prompt.push_str("\n----------------------------------------\n");

    // ---- Current positions ----（原本這段整個保留）
    prompt.push_str(
        &format!(
            "Below is our current open futures positions for each symbol (ignoring tiny dust positions < ~{:.1} USDT notional):\n",
            DUST_NOTIONAL_THRESHOLD
        )
    );
    let fut_pos_cache = FUTURES_POSITIONS_CACHE.lock().await;
    for (sym, pos) in fut_pos_cache.iter() {
        // 忽略名目價值太小的殘倉，不讓 LLM 看到
        if pos.notional < DUST_NOTIONAL_THRESHOLD {
            continue;
        }
        prompt.push_str(&format!("{}: {:#?}\n", sym, pos));
    }
    drop(fut_pos_cache);

    prompt.push_str("\n----------------------------------------\n");
    prompt.push_str("Our current USDT wallet status:\n");
    let fut_usdt_cache = FUTURES_USDT_WALLET_CACHE.lock().await;
    prompt.push_str(&format!("{:?}\n", fut_usdt_cache));
    prompt.push_str("----------------------------------------\n\n");

    // ---- 後面整段 schema / 規則 / examples 通通沿用你原本的內容 ----
    prompt.push_str("Now, analyze the overall market and decide whether to trade.\n");
    prompt.push_str(
        "Return your decision STRICTLY as a valid JSON object following this schema:\n\n",
    );
    prompt.push_str(
        r#"{
  "symbol": "string or null",          // Example: "BTCUSDT" — coin pair to trade (null if not applicable)
  "is_long": true or false or null,    // true = long, false = short, null = undecided
  "should_trade": true or false,       // whether you recommend executing a trade
  "reduce_only": true or false or null,// true when EXIT (always FULL close); false when opening; null if no trade
  "size_tier": "FULL" | "REDUCED" | "SMALL" | null, // for ENTRY only; for EXIT always use "FULL"
  "comment": "string"                  // concise reasoning about market and position state
}"#,
    );

    // 再加上這段 constraint：如果要 trade，symbol 一定要等於這次給的
    prompt.push_str(&format!(
        r#"

Additional constraints for THIS round:
- You are only allowed to consider symbol "{}".
- If "should_trade" is true, then "symbol" MUST be exactly "{}".
- If you do NOT want to trade this symbol, set:
  - "should_trade": false
  - "symbol": null
  - "is_long": null
  - "reduce_only": null
  - "size_tier": null
"#,
        sym_upper, sym_upper
    ));

    // 下面這些 section 就用你原來的那一大段全文貼回來就好：
    //  - ### Output rules
    //  - ### Position Exit via Offset
    //  - ### Regime & Trend-Following
    //  - ### Discipline
    //  - ### Risk Control
    //  - ### Example outputs
    //
    // 我直接把你原本的後半段原封不動接在後面：

    prompt.push_str(
        r#"

### Output rules
- Output only pure JSON — no markdown or extra text.
- If NO trade:
  - set "should_trade": false
  - set "symbol", "is_long", "reduce_only", "size_tier" to null
  - keep a brief "comment".
- If ENTRY:
  - Set "reduce_only": false
  - Choose "size_tier" = "FULL" | "REDUCED" | "SMALL".
  - The engine will compute the actual quantity based on your tier and risk caps.
- If EXIT:
  - Set "should_trade": true
  - Set "reduce_only": true
  - "size_tier" is OPTIONAL and will be IGNORED by the engine (you may set it to null).
  - The engine will ALWAYS fully close the existing position for that symbol using a reduce-only market order.
- Keep "comment" within 1–3 sentences. Explain trend and entry/exit quality only.
- Do not include additional fields.

"#,
    );

    prompt.push_str(
        r#"### Position Exit via Offset (no schema change)
When an existing position should be CLOSED, issue an **offset order** using the SAME symbol and the OPPOSITE direction, sized to the current absolute position (always full close). Use the same schema above:

- Set "should_trade": true
- "symbol": the open position's symbol (e.g., "BTCUSDT")
- "is_long": opposite of the current position (long → false; short → true)
- "reduce_only": true (exiting)
- "size_tier": "FULL" (exits are always full closes)
- "comment": MUST start with the token "EXIT_OFFSET:" followed by a brief reason (1–2 sentences)

This EXIT action does **not** count as pyramiding/hedging. The executor will submit **reduce-only** orders so net exposure never flips unintentionally (leverage remains 10x as configured).

#### Exit Triggers (pick the first that applies)
- 1H structure break against the position:
  - Long → 1H close below EMA50 **and** MACD(1H) flips negative with a lower low → exit.
  - Short → 1H close above EMA50 **and** MACD(1H) flips positive with a higher high → exit.
- Risk bound reached: unrealized loss ≲ −1R based on implied SL distance → exit.
- Momentum stall near +1.5–2.5R: MACD(1H) histogram fades ≥3 bars or price diverges from EMA20(1H) → exit.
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

Example B — Full exit a short via long offset:
{
  "symbol": "BTCUSDT",
  "is_long": true,
  "should_trade": true,
  "reduce_only": true,
  "size_tier": "FULL",
  "comment": "EXIT_OFFSET: ~1.7R reached; 1H momentum fading; close full."
}
"#,
    );

    prompt.push_str(
        r#"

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
"#,
    );

    prompt.push_str(
        r#"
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
"#,
    );

    prompt.push_str(
        r#"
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
"#,
    );

    prompt.push_str(
        r#"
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
"#,
    );

    Ok(prompt)
}

/// 由 AI 生成的交易決策資料
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiTradeDecision {
    /// 幣種符號，例如 "BTCUSDT"
    pub symbol: Option<String>,

    /// 是否做多 (true = 多單, false = 空單)
    pub is_long: Option<bool>,

    /// 只減倉（true）或可開新倉（false）
    pub reduce_only: Option<bool>,

    /// 建議倉位等級："FULL" | "REDUCED" | "SMALL"
    pub size_tier: Option<String>,

    /// 是否應該進行交易 (true = 要下單, false = 不下單)
    pub should_trade: bool,

    /// AI 對市場與持倉的綜合描述
    pub comment: String,
}

fn normalize_size_tier(t: Option<&str>, is_exit: bool) -> &'static str {
    if is_exit {
        // ✅ EXIT 一律當作 FULL，用來兼容舊呼叫
        "FULL"
    } else {
        match t {
            Some(s) if s.eq_ignore_ascii_case("FULL") => "FULL",
            Some(s) if s.eq_ignore_ascii_case("REDUCED") => "REDUCED",
            Some(s) if s.eq_ignore_ascii_case("SMALL") => "SMALL",
            _ => "SMALL", // 開倉默認保守
        }
    }
}

/// 每個 tier 對應「margin / equity」占比（單一 symbol）
/// is_chase = true 時允許更積極（FULL 最多 7%）
fn margin_pct_for_entry_tier(tier: &str, is_chase: bool) -> f64 {
    match (tier, is_chase) {
        ("FULL", false) => 0.05, // 平時單 symbol cap 5%
        ("FULL", true) => 0.07,  // 追擊時單 symbol cap 7%
        ("REDUCED", false) => 0.03,
        ("REDUCED", true) => 0.04,
        ("SMALL", false) => 0.015,
        ("SMALL", true) => 0.02,
        _ if is_chase => 0.02,
        _ => 0.015,
    }
}

/// 出場時，對應要關掉原始倉位的比例
fn exit_frac_for_tier(tier: &str) -> f64 {
    match tier {
        "FULL" => 1.0,    // 關掉 100%
        "REDUCED" => 0.5, // 大約 50%
        "SMALL" => 0.25,  // 大約 25%
        _ => 1.0,
    }
}

/// 估算 Futures 總 equity = USDT balance + 所有倉位未實現損益
async fn calc_futures_equity() -> f64 {
    let wallet = FUTURES_USDT_WALLET_CACHE.lock().await.clone();
    let positions = FUTURES_POSITIONS_CACHE.lock().await.clone();

    let total_upnl: f64 = positions.values().map(|p| p.unrealized_pnl).sum();
    wallet.balance + total_upnl
}

/// 開新倉：由 tier + 是否追擊 + 25% 同向 cap 算出實際合約數量
async fn calc_entry_qty_from_tier(symbol: &str, is_long: bool, tier: &str) -> anyhow::Result<f32> {
    // 先算多 / 空 已用 margin 比例 + equity
    let (long_used_pct, short_used_pct, equity) = calc_directional_margin_usage_and_equity().await;

    if equity <= 0.0 {
        anyhow::bail!("equity <= 0, 跳過開倉");
    }

    // 現價
    let price = get_price(symbol).await?;
    if price <= 0.0 {
        anyhow::bail!("price <= 0, 跳過開倉");
    }

    // 判斷這筆是不是「追擊單」(price 距 EMA20(1H) > 2×ATR14(1H))
    let is_chase = match is_chase_zone(symbol).await {
        Ok(b) => b,
        Err(e) => {
            warn!("⚠️ 判斷追擊區失敗（當作非追擊處理）: {}", e);
            false
        }
    };

    // Detect regime for position sizing
    let regime = match detect_chop_regime(symbol).await {
        Ok(r) => r,
        Err(e) => {
            warn!("⚠️ 偵測 regime 失敗（當作正常處理）: {}", e);
            RegimeState::NormalOrTrend
        }
    };

    // 基礎 per-symbol margin%，追擊時 FULL 可到 7%，CHOP 時減半
    let base_margin_pct = margin_pct_for_entry_tier(tier, is_chase);
    let regime_adjusted_margin_pct = match regime {
        RegimeState::Chop => base_margin_pct * 0.5, // Reduce size in CHOP
        RegimeState::NormalOrTrend => base_margin_pct,
    };

    // 方向性 cap：同方向 margin 不超過 25% equity
    let dir_used_pct = if is_long {
        long_used_pct
    } else {
        short_used_pct
    };
    let max_dir_pct = 0.25_f64;
    let remaining_dir_pct = (max_dir_pct - dir_used_pct).max(0.0);

    if remaining_dir_pct <= 0.0 {
        anyhow::bail!(
            "directional exposure cap reached: used {:.3}, max {:.3}",
            dir_used_pct,
            max_dir_pct
        );
    }

    let lev = 10.0_f64;

    // 理論上這筆單想用的 margin（由 tier 決定）
    let margin_target = equity * regime_adjusted_margin_pct;
    // 方向性 cap 允許的最大 margin
    let margin_cap_by_direction = equity * remaining_dir_pct;

    // 實際可用 margin = min(這筆想用的, 方向 cap)
    let final_margin = margin_target.min(margin_cap_by_direction);

    if final_margin <= 0.0 {
        anyhow::bail!(
            "final_margin <= 0, base_pct={:.4}, remaining_dir_pct={:.4}",
            base_margin_pct,
            remaining_dir_pct
        );
    }

    // qty ≈ margin * lev / price
    let qty = final_margin * lev / price;

    if qty <= 0.0 {
        anyhow::bail!(
            "計算出 qty <= 0, tier={}, equity={}, price={}, final_margin={}",
            tier,
            equity,
            price,
            final_margin
        );
    }

    Ok(qty as f32)
}

/// 平倉（EXIT_OFFSET）：由 tier 決定關掉當前倉位的比例
/// 平倉（EXIT_OFFSET）：一律把目前倉位全清掉（多給 1% 給 reduce_only 吃掉）
/// tier 參數會被忽略，保留只是為了相容舊的呼叫介面
async fn calc_exit_qty_from_tier(symbol: &str, _tier: &str) -> anyhow::Result<f32> {
    let positions = FUTURES_POSITIONS_CACHE.lock().await;
    let pos = positions
        .get(symbol)
        .ok_or_else(|| anyhow::anyhow!("symbol {} 沒有未平倉部位", symbol))?;

    // 一律全平（多給 1% 預防殘留，由 reduce_only 保證不會反向開倉）
    let qty = pos.qty.abs() * 1.01_f64;

    if qty <= 0.0 {
        anyhow::bail!("計算出 exit qty <= 0, pos_qty={}", pos.qty);
    }

    Ok(qty as f32)
}

/// 估算多頭 / 空頭 已使用 margin 比例（相對於 equity），同時回傳 equity
async fn calc_directional_margin_usage_and_equity() -> (f64, f64, f64) {
    let wallet = FUTURES_USDT_WALLET_CACHE.lock().await.clone();
    let positions_map = FUTURES_POSITIONS_CACHE.lock().await.clone();

    // equity = 錢包 + 所有倉位未實現損益
    let total_upnl: f64 = positions_map.values().map(|p| p.unrealized_pnl).sum();
    let equity = wallet.balance + total_upnl;

    let lev = 10.0_f64;
    let mut long_margin = 0.0_f64;
    let mut short_margin = 0.0_f64;

    for p in positions_map.values() {
        let margin = p.notional / lev;
        if p.side.eq_ignore_ascii_case("LONG") {
            long_margin += margin;
        } else if p.side.eq_ignore_ascii_case("SHORT") {
            short_margin += margin;
        }
    }

    if equity <= 0.0 {
        return (0.0, 0.0, equity);
    }

    (long_margin / equity, short_margin / equity, equity)
}

/// 自動清理名目價值太小的期貨倉位（dust）
/// - threshold_notional: 名目價值門檻，小於這個就嘗試用 reduce_only 全平
pub async fn cleanup_dust_futures_positions(threshold_notional: f64) -> anyhow::Result<()> {
    // 先 clone 出來，避免在持有 lock 的情況下 await
    let positions_map = {
        let lock = FUTURES_POSITIONS_CACHE.lock().await;
        lock.clone()
    };

    for (sym, p) in positions_map {
        // notional == 0 或太大就不用管
        if p.notional <= 0.0 || p.notional >= threshold_notional {
            continue;
        }

        let qty = p.qty.abs() as f32;
        if qty <= 0.0 {
            continue;
        }

        // 反向下單才能平倉
        let exit_is_long = match p.side.to_uppercase().as_str() {
            "LONG" => false, // 原本是多 → 用空（is_long=false）平
            "SHORT" => true, // 原本是空 → 用多（is_long=true）平
            _ => p.qty < 0.0,
        };

        info!(
            "[DUST_CLEANUP] {} side={} qty={:.6} notional={:.3} → send reduce_only offset",
            sym, p.side, qty, p.notional
        );

        // 稍微 +1%，反正 reduce_only 不會翻倉
        if let Err(e) = futures_market_entry_10x(&sym, exit_is_long, qty * 1.01_f32, true).await {
            warn!("[DUST_CLEANUP_ERR] {}: {}", sym, e);
        }
    }

    Ok(())
}

/// 根據目前期貨持倉，同步 / 更新每個 symbol 的 trailing 狀態：
/// - 第一次看到某個持倉時：用 1H ATR(14) 建立 initial_stop 與風險單位
/// - 之後每次更新：刷新 peak_r 與 locked_r（2R / 3R 階梯）
async fn sync_trailing_states_with_positions(
    positions_map: &HashMap<String, FuturesPositionInfo>,
) -> Result<()> {
    use reqwest::Client;

    let mut trail_map = TRAILING_STATE_CACHE.lock().await;

    // 先把已經平掉的 symbol 刪掉
    trail_map.retain(|sym, _| positions_map.contains_key(sym));

    // 一個 http client 共用
    let http = Client::builder().build()?;

    for (sym, pos) in positions_map {
        if pos.qty.abs() < 1e-8 {
            continue;
        }

        // 先拿或建立一個 state
        let state = trail_map
            .entry(sym.clone())
            .or_insert_with(|| TrailingState {
                symbol: sym.clone(),
                is_long: pos.side.eq_ignore_ascii_case("LONG"),
                entry_price: pos.entry_price,
                initial_stop: f64::NAN,
                atr14_1h: f64::NAN,
                peak_r: 0.0,
                locked_r: 0.0,
                r_cur_3m: 0.0,
            });

        // 若還沒初始化 ATR / initial_stop，就用目前 entry_price + 1H ATR 建立
        if !state.initial_stop.is_finite() || !state.atr14_1h.is_finite() {
            let kl_1h = fetch_klines(&http, sym, "1h", 200).await?;
            if kl_1h.len() < 50 {
                // 資料不夠就先跳過，下次再試
                continue;
            }
            let atr14_1h = atr_last(&kl_1h, 14)?;
            if atr14_1h <= 0.0 {
                continue;
            }

            // Detect regime and set ATR multiplier
            let regime = detect_chop_regime(sym)
                .await
                .unwrap_or(RegimeState::NormalOrTrend);

            let atr_mult = match regime {
                RegimeState::Chop => ATR_MULT_CHOP,
                RegimeState::NormalOrTrend => ATR_MULT_NORMAL_TREND,
            };

            let initial_stop = if state.is_long {
                pos.entry_price - atr_mult * atr14_1h
            } else {
                pos.entry_price + atr_mult * atr14_1h
            };

            state.entry_price = pos.entry_price;
            state.atr14_1h = atr14_1h;
            state.initial_stop = initial_stop;
        }

        // 用 entry_price 與 initial_stop 算「1R 的價格距離」
        let risk_per_unit = (state.entry_price - state.initial_stop).abs();
        if risk_per_unit <= 0.0 {
            continue;
        }

        // ✅ 用 3m close 而不是 mark_price 來算當前 R 值
        let kl_3m = fetch_klines(&http, sym, "3m", 50).await?;
        if kl_3m.len() < 10 {
            // 3m 資料太少就先不要更新 trailing，等下一輪
            continue;
        }
        let last_close_3m = kl_3m.last().unwrap().close;

        let r_cur = if state.is_long {
            (last_close_3m - state.entry_price) / risk_per_unit
        } else {
            (state.entry_price - last_close_3m) / risk_per_unit
        };

        // 記起來給 try_trailing_exit 用
        state.r_cur_3m = r_cur;

        // 更新 peak R
        if r_cur > state.peak_r {
            state.peak_r = r_cur;
        }

        // 階梯式鎖 R：
        //   過 2R：至少鎖 0.5R
        //   過 3R：至少鎖 2R
        if state.peak_r >= 3.0 {
            state.locked_r = state.locked_r.max(2.0);
        } else if state.peak_r >= 2.0 {
            state.locked_r = state.locked_r.max(0.5);
        }
    }

    Ok(())
}

/// 檢查某個 symbol 是否觸發 ATR+R trailing exit：
/// - 若 locked_r <= 0：表示這單尚未到 2R / 3R，不做事
/// - 若 current R <= locked_r：直接用 reduce_only 市價全平，並回傳 true
async fn try_trailing_exit(symbol_pair: &str) -> anyhow::Result<bool> {
    let sym = symbol_pair.to_uppercase();

    // 先拿當前持倉
    let positions_map = FUTURES_POSITIONS_CACHE.lock().await.clone();
    let pos = match positions_map.get(&sym) {
        Some(p) => p.clone(),
        None => return Ok(false), // 沒倉位就不用管
    };
    drop(positions_map);

    // 再拿 trailing 狀態
    let trail_map = TRAILING_STATE_CACHE.lock().await;
    let state = match trail_map.get(&sym) {
        Some(s) => s.clone(),
        None => return Ok(false), // 還沒初始化，就等下一輪
    };

    // 保險一下：風險單位要有算出來
    let risk_per_unit = (state.entry_price - state.initial_stop).abs();
    if risk_per_unit <= 0.0 {
        return Ok(false);
    }

    // ✅ 不再用 mark_price 算，改用「sync_trailing_states_with_positions 裡用 3m close 算好的 R」
    let r_cur = state.r_cur_3m;

    // Hard R stop: exit if loss reaches HARD_STOP_R (e.g. -1.2R)
    if r_cur <= HARD_STOP_R {
        let exit_is_long = !state.is_long; // offset 方向
        let qty = pos.qty.abs() as f32 * 1.01_f32; // 多給 1%
        if qty <= 0.0 {
            return Ok(false);
        }

        info!(
            "[HARD_R_STOP] {} offset {} qty={:.6} r_cur={:.3} (hard stop at {:.2}R)",
            sym,
            if exit_is_long { "LONG" } else { "SHORT" },
            qty,
            r_cur,
            HARD_STOP_R,
        );

        // 先把 map 的 lock 放掉再 await
        drop(trail_map);

        if let Err(e) = futures_market_entry_10x(&sym, exit_is_long, qty, true).await {
            error!("[HARD_R_STOP_ERR] {}: {}", sym, e);
            return Ok(false);
        }

        // 出場成功後，把這個 symbol 的 trailing 狀態清掉
        let mut trail_map = TRAILING_STATE_CACHE.lock().await;
        trail_map.remove(&sym);

        // ✅ 同時把持倉等級清掉
        {
            let mut tier_map = POSITION_TIER_CACHE.lock().await;
            tier_map.remove(&sym);
        }

        return Ok(true);
    }

    if state.locked_r <= 0.0 {
        return Ok(false); // 還沒鎖 R，不動
    }

    // 若還在 locked_r 之上，先讓他跑，還不平
    if r_cur > state.locked_r {
        return Ok(false);
    }

    // 走到這裡表示：peak_r 曾經 ≥ 2R/3R，且現在已經回吐到 <= locked_r
    // → 直接 reduce_only 市價全平
    let exit_is_long = !state.is_long; // offset 方向
    let qty = pos.qty.abs() as f32 * 1.01_f32; // 多給 1%
    if qty <= 0.0 {
        return Ok(false);
    }

    info!(
        "[TRAIL_EXIT] {} offset {} qty={:.6} r_cur={:.3} locked_r={:.3} peak_r={:.3}",
        sym,
        if exit_is_long { "LONG" } else { "SHORT" },
        qty,
        r_cur,
        state.locked_r,
        state.peak_r
    );

    // 先把 map 的 lock 放掉再 await
    drop(trail_map);

    if let Err(e) = futures_market_entry_10x(&sym, exit_is_long, qty, true).await {
        error!("[TRAIL_EXIT_ERR] {}: {}", sym, e);
        return Ok(false); // 出單失敗就不要整個炸掉 loop
    }

    // 出場成功後，把這個 symbol 的 trailing 狀態清掉
    let mut trail_map = TRAILING_STATE_CACHE.lock().await;
    trail_map.remove(&sym);

    // ✅ 同時把持倉等級清掉
    {
        let mut tier_map = POSITION_TIER_CACHE.lock().await;
        tier_map.remove(&sym);
    }

    Ok(true)
}

async fn predict_and_trade(symbol_pair: &str) -> anyhow::Result<()> {
    // 先檢查這個 symbol 是否已經觸發 ATR+R trailing 出場
    // 若觸發，就直接出場並略過本輪 LLM 決策
    if try_trailing_exit(symbol_pair).await? {
        return Ok(());
    }

    let prompt = gen_full_prompt(symbol_pair).await?;
    // let model = "gpt-oss:120b";
    let model = "qwen3:30b-a3b-thinking-2507-q8_0";
    let res = call_llm(prompt, model).await?;

    // 解析
    let decision: AiTradeDecision = match serde_json::from_str(&res) {
        Ok(d) => d,
        Err(e) => {
            error!("[ERR] parse decision failed: {e}");
            error!("[RAW] {}", res);
            anyhow::bail!(e);
        }
    };

    // 如果 LLM 說不要 trade，直接略過
    if !decision.should_trade {
        info!("[SKIP] {} | {}", symbol_pair, decision.comment);
        return Ok(());
    }

    // 🔹 強制：如果要 trade，symbol 必須等於這次指定的 symbol_pair
    if let Some(sym) = decision.symbol.as_ref() {
        if sym.to_uppercase() != symbol_pair.to_uppercase() {
            info!(
                "[SKIP] model returned symbol {} != prompt symbol {}, ignoring",
                sym, symbol_pair
            );
            return Ok(());
        }
    } else {
        info!(
            "[SKIP] model did not set symbol for this round (expected {})",
            symbol_pair
        );
        return Ok(());
    }

    // 判斷 EXIT 還是 ENTRY
    let is_exit = decision.reduce_only.unwrap_or(false);
    let size_tier = normalize_size_tier(decision.size_tier.as_deref(), is_exit);

    match (
        decision.symbol.as_deref(),
        decision.is_long,
        decision.reduce_only,
    ) {
        (Some(sym), Some(is_long), Some(reduce_only)) => {
            // 再保險一次
            if sym.to_uppercase() != symbol_pair.to_uppercase() {
                info!(
                    "[SKIP] symbol mismatch after normalization: {} vs {}",
                    sym, symbol_pair
                );
                return Ok(());
            }

            // 由 tier 算實際數量
            let qty_res = if reduce_only {
                // EXIT_OFFSET：從現有倉位關一部分
                calc_exit_qty_from_tier(sym, size_tier).await
            } else {
                // 開新倉
                calc_entry_qty_from_tier(sym, is_long, size_tier).await
            };

            let amount = match qty_res {
                Ok(q) if q > 0.0 => q,
                Ok(_) => {
                    info!(
                        "[SKIP] 計算出的下單量為 0，symbol={} tier={}",
                        sym, size_tier
                    );
                    return Ok(());
                }
                Err(e) => {
                    error!(
                        "[ERR] 無法根據 tier 計算下單量: symbol={} tier={} err={}",
                        sym, size_tier, e
                    );
                    return Ok(());
                }
            };

            info!(
                "[PLAN] {} {} amount={} tier={} lev=10x {}",
                sym,
                if is_long { "LONG" } else { "SHORT" },
                amount,
                size_tier,
                decision.comment
            );

            if let Err(e) = futures_market_entry_10x(sym, is_long, amount, reduce_only).await {
                error!("[ERR] order failed: {e}");
                anyhow::bail!(e);
            }
            info!("[OK] order submitted");

            // ✅ 如果是開新倉（reduce_only=false），記錄持倉等級
            if !reduce_only {
                if let Some(tier_enum) = PositionSizeTier::from_str(size_tier) {
                    let mut tier_map = POSITION_TIER_CACHE.lock().await;
                    tier_map.insert(sym.to_uppercase(), tier_enum);
                }
            } else {
                // EXIT：假設是全平，把持倉等級刪掉
                let mut tier_map = POSITION_TIER_CACHE.lock().await;
                tier_map.remove(&sym.to_uppercase());
            }
        }
        _ => {
            info!(
                "[SKIP] incomplete fields for {}: symbol={:?} is_long={:?} reduce_only={:?} size_tier={:?}",
                symbol_pair,
                decision.symbol,
                decision.is_long,
                decision.reduce_only,
                decision.size_tier
            );
        }
    }

    Ok(())
}

async fn predict_and_trading_loop() -> anyhow::Result<()> {
    spawn(async {
        loop {
            for base in TRACE_TARGETS.iter() {
                let symbol_pair = format!("{}USDT", base.to_uppercase());
                while let Err(e) = predict_and_trade(&symbol_pair).await {
                    error!(
                        "⚠️Error in predict_and_trade for {}: {:?}",
                        symbol_pair,
                        e.to_string().split('\n').next().unwrap_or("")
                    );
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
                // 如覺得太頻繁可以在這裡加短暫 sleep
                tokio::time::sleep(Duration::from_secs(1)).await;
            }

            // 保留你原本的大節奏：每輪跑完所有 symbol 再等 10 秒
            tokio::time::sleep(Duration::from_secs(3000)).await;
        }
    });
    Ok(())
}

/// 給 UI / Discord 用：把目前快取裡的 regime 變成簡單中文
async fn get_chop_text(symbol: &str) -> String {
    let key = symbol.to_uppercase();
    let cache = REGIME_STATE_CACHE.lock().await;

    match cache.get(&key).copied() {
        Some(RegimeState::Chop) => "CHOP / 震盪".to_string(),
        Some(RegimeState::NormalOrTrend) => "正常 / 趨勢".to_string(),
        None => "狀態未知".to_string(), // 還沒算過或剛開機
    }
}

pub async fn discord_update_loop() -> anyhow::Result<()> {
    // 先等 60 秒，讓整個系統先跑穩
    sleep(Duration::from_secs(60)).await;

    tokio::spawn(async move {
        let mut first_time = true;

        loop {
            // 1) 讀 futures 錢包（USDT）與持倉快取
            let wallet = {
                let w = FUTURES_USDT_WALLET_CACHE.lock().await.clone();
                w
            };

            let positions_map = {
                let m = FUTURES_POSITIONS_CACHE.lock().await.clone();
                m
            };

            // 2) 把持倉攤平成 Vec，依照 symbol 排序（固定順序）
            let mut positions: Vec<_> = positions_map.values().cloned().collect();
            positions.sort_by(|a, b| a.symbol.cmp(&b.symbol));

            // 3) 聚合數據：總名目價值 / 總浮動損益
            let mut lines: Vec<String> = Vec::new();
            let mut total_notional: f64 = 0.0;
            let mut total_upnl: f64 = 0.0;

            // 收集「每個 symbol 的 CHOP 狀態」文字（預設先用「未知」，之後你可以接上真正偵測結果）
            let mut chop_info_lines: Vec<String> = Vec::new();

            for p in &positions {
                total_notional += p.notional;
                total_upnl += p.unrealized_pnl;

                // ✅ 從全域快取讀這個 symbol 的 regime 狀態
                let chop_status = get_chop_text(&p.symbol).await;
                chop_info_lines.push(format!("{}: {}", p.symbol, chop_status));

                // 每筆持倉簡報（簡單版）
                // LONG / SHORT 你可以理解為 多 / 空
                lines.push(format!(
                    "{} {} 數量={:.6} 進場={:.6} → 現價={:.6} | 名目={:.3} | 浮動PnL={:.3}",
                    p.symbol,
                    p.side, // LONG / SHORT（多 / 空）
                    p.qty,
                    p.entry_price,
                    p.mark_price,
                    p.notional,
                    p.unrealized_pnl
                ));
            }

            // 4) 錢包與權益
            let wallet_balance = wallet.balance;
            let margin_balance = wallet_balance + total_upnl; // 真正的 Equity / MarginBalance

            // 時間
            let now_str = Utc::now().format("%Y-%m-%d %H:%M:%S UTC");

            // CHOP / Regime 簡報（如果沒有持倉，就顯示「無持倉」）
            let chop_summary = if chop_info_lines.is_empty() {
                "目前無持倉，CHOP 狀態暫不顯示。".to_string()
            } else {
                format!("CHOP / 市場狀態：{}", chop_info_lines.join("， "))
            };

            // 5) 標題（中文、精簡）
            let header = format!(
                "📊 永續合約狀態更新 | ⏱ {}\n\
                 💼 錢包餘額: **{:.3} USDT**\n\
                 🧮 浮動損益(uPnL): **{:.3} USDT**\n\
                 🟣 權益(Equity/MarginBalance): **{:.3} USDT**\n\
                 📈 總名目價值: **{:.3} USDT**\n\
                 {}\n\
                 ────────────────────────────────",
                now_str, wallet_balance, total_upnl, margin_balance, total_notional, chop_summary,
            );

            // 6) 組持倉列表（注意 Discord 2000 字上限）
            let mut body = String::new();
            if lines.is_empty() {
                body.push_str("目前沒有任何未平倉部位。");
            } else {
                body.push_str("持倉明細：\n");

                let mut acc = String::new();
                for (i, ln) in lines.iter().enumerate() {
                    let candidate = if acc.is_empty() {
                        format!("• {}\n", ln)
                    } else {
                        format!("{}• {}\n", acc, ln)
                    };

                    // 預留一些空間給 header + 尾註，避免超過 2000 字元
                    if header.len() + candidate.len() + 100 > 1900 {
                        acc.push_str(&format!("…（其餘 {} 筆持倉略）\n", lines.len() - i));
                        break;
                    }

                    acc = candidate;
                }

                body.push_str(&acc);
            }

            let message = format!("{}\n{}", header, body);

            // 7) 發送到 Discord
            if let Err(e) = async {
                let bot = DISCORD_BOT.lock().await;
                bot.send_message(&message).await
            }
            .await
            {
                first_time = true;
                error!("❌ 發送 Discord 更新失敗: {}", e);
            } else if first_time {
                info!("✅ Discord 更新啟動成功，之後每 10 分鐘更新一次");
                first_time = false;
            }

            // 8) 間隔 10 分鐘再更新一次
            sleep(Duration::from_secs(600)).await;
        }

        #[allow(unreachable_code)]
        Ok::<(), anyhow::Error>(())
    });

    Ok(())
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter("info") // 可用 RUST_LOG 控制
        .with_target(false) // 顯示模組名稱
        .with_level(true) // 顯示等級 INFO/WARN/ERROR
        .with_line_number(true)
        .init();
    info!("🚀 Application started");

    // 啟動 Discord Bot 更新迴圈
    {
        let discord_bot_token = std::env::var("DISCORD_BOT_TOKEN")
            .expect("Missing DISCORD_BOT_TOKEN environment variable");
        let discord_channel_id = std::env::var("DISCORD_CHANNEL_ID")
            .expect("Missing DISCORD_CHANNEL_ID environment variable")
            .parse::<u64>()
            .expect("DISCORD_CHANNEL_ID must be a valid u64");

        let mut bot = DISCORD_BOT.lock().await;
        bot.init_and_start(
            discord_bot_token,
            discord_channel_id,
        )
        .await?;
        bot.send_message("🚀Binance Trader Bot Start🚀").await?;
    }
    discord_update_loop().await?;

    // Trading part
    renew_price_cache_loop().await?;
    tokio::time::sleep(Duration::from_secs(1)).await;
    renew_lot_size_cache_loop().await?;
    tokio::time::sleep(Duration::from_secs(1)).await;
    renew_futures_positions_and_usdt().await?;
    tokio::time::sleep(Duration::from_secs(5)).await;
    predict_and_trading_loop().await?;

    loop {
        sleep(Duration::from_secs(1)).await;
    }
    #[allow(unreachable_code)]
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_macd_series() {
        let prompt = gen_full_prompt("BTCUSDT").await.unwrap();
        println!("Generated Prompt:\n{}", prompt);
    }

    #[tokio::test]
    async fn test_prompt() {
        renew_futures_positions_and_usdt().await.unwrap();
        renew_price_cache_loop().await.unwrap();
        sleep(Duration::from_secs(5)).await;
        let prompt = gen_full_prompt("BTCUSDT").await.unwrap();
        println!("Generated Prompt:\n{}", prompt);
    }
}
