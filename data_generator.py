# ============================================================
# FX PRICING ENGINE — DATA GENERATOR (FAST VERSION)
# Generates realistic synthetic FX trade history
# Author: Yashodhan Sharma
# ============================================================

import numpy as np
import pandas as pd
import os

np.random.seed(42)

print("=" * 60)
print("  FX PRICING ENGINE — DATA GENERATOR")
print("=" * 60)

# ============================================================
# 1. DEFINE CLIENTS
# ============================================================

clients = pd.DataFrame([
    {'id': 'BMW_Treasury', 'type': 'Corporate', 'toxicity_true': 0.10, 'avg_size': 8},
    {'id': 'Siemens_Treasury', 'type': 'Corporate', 'toxicity_true': 0.12, 'avg_size': 12},
    {'id': 'Nestle_Treasury', 'type': 'Corporate', 'toxicity_true': 0.08, 'avg_size': 15},
    {'id': 'SAP_Treasury', 'type': 'Corporate', 'toxicity_true': 0.15, 'avg_size': 6},
    {'id': 'Airbus_Treasury', 'type': 'Corporate', 'toxicity_true': 0.11, 'avg_size': 20},
    {'id': 'Citadel', 'type': 'Hedge Fund', 'toxicity_true': 0.85, 'avg_size': 25},
    {'id': 'Millennium', 'type': 'Hedge Fund', 'toxicity_true': 0.78, 'avg_size': 20},
    {'id': 'Bridgewater', 'type': 'Hedge Fund', 'toxicity_true': 0.55, 'avg_size': 50},
    {'id': 'DE_Shaw', 'type': 'Hedge Fund', 'toxicity_true': 0.82, 'avg_size': 15},
    {'id': 'Two_Sigma', 'type': 'Hedge Fund', 'toxicity_true': 0.88, 'avg_size': 10},
    {'id': 'BlackRock', 'type': 'Asset Manager', 'toxicity_true': 0.35, 'avg_size': 40},
    {'id': 'Vanguard', 'type': 'Asset Manager', 'toxicity_true': 0.25, 'avg_size': 35},
    {'id': 'Allianz_GI', 'type': 'Asset Manager', 'toxicity_true': 0.30, 'avg_size': 20},
    {'id': 'DWS', 'type': 'Asset Manager', 'toxicity_true': 0.28, 'avg_size': 15},
    {'id': 'Amundi', 'type': 'Asset Manager', 'toxicity_true': 0.32, 'avg_size': 25},
    {'id': 'Deutsche_Bank', 'type': 'Bank', 'toxicity_true': 0.45, 'avg_size': 30},
    {'id': 'BNP_Paribas', 'type': 'Bank', 'toxicity_true': 0.42, 'avg_size': 25},
    {'id': 'Barclays', 'type': 'Bank', 'toxicity_true': 0.48, 'avg_size': 20},
    {'id': 'Norges_Bank', 'type': 'Sovereign', 'toxicity_true': 0.05, 'avg_size': 80},
    {'id': 'SNB', 'type': 'Sovereign', 'toxicity_true': 0.07, 'avg_size': 100},
])

print(f"\n  Clients defined: {len(clients)}")

# ============================================================
# 2. DEFINE PAIRS
# ============================================================

pair_names = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCHF']
pair_mids = [1.0850, 1.2700, 149.50, 0.6550, 0.8750]
pair_pips = [0.0001, 0.0001, 0.01, 0.0001, 0.0001]
pair_base_spreads = [0.8, 1.0, 0.8, 1.2, 1.0]

# ============================================================
# 3. GENERATE ALL TRADES AT ONCE (VECTORIZED = FAST)
# ============================================================

N_TRADES = 10000

print(f"  Generating {N_TRADES} trades...")

# Random client for each trade
client_indices = np.random.randint(0, len(clients), N_TRADES)
trade_clients = clients.iloc[client_indices].reset_index(drop=True)

# Random pair for each trade
pair_indices = np.random.choice(
    len(pair_names), N_TRADES,
    p=[0.30, 0.25, 0.25, 0.10, 0.10]
)

# Random direction
directions = np.random.choice([1, -1], N_TRADES)
direction_labels = np.where(directions == 1, 'BUY', 'SELL')

# Random timestamps across 2024
start_ts = pd.Timestamp('2024-01-02')
end_ts = pd.Timestamp('2024-12-31')
total_seconds = int((end_ts - start_ts).total_seconds())
random_seconds = np.random.randint(0, total_seconds, N_TRADES)
timestamps = start_ts + pd.to_timedelta(random_seconds, unit='s')
timestamps = pd.Series(timestamps.sort_values()).reset_index(drop=True)

# Filter to weekdays only
weekday_mask = timestamps.dt.weekday < 5
timestamps = timestamps[weekday_mask].reset_index(drop=True)

# Adjust N to match filtered count
N = len(timestamps)
client_indices = client_indices[:N]
trade_clients = clients.iloc[client_indices].reset_index(drop=True)
pair_indices = pair_indices[:N]
directions = directions[:N]
direction_labels = direction_labels[:N]

print(f"  After filtering weekends: {N} trades")

# Hours
hours = timestamps.dt.hour.values

# Vol regime
vol_regimes = np.random.choice(
    ['low', 'normal', 'elevated', 'high', 'crisis'],
    N,
    p=[0.15, 0.45, 0.25, 0.12, 0.03]
)
vol_multipliers = np.where(vol_regimes == 'low', 0.6,
                  np.where(vol_regimes == 'normal', 1.0,
                  np.where(vol_regimes == 'elevated', 1.5,
                  np.where(vol_regimes == 'high', 2.5, 4.0))))

# Trade sizes (in millions)
avg_sizes = trade_clients['avg_size'].values.astype(float)
sizes = np.maximum(1, np.round(avg_sizes * np.exp(np.random.normal(0, 0.4, N)))).astype(int)

# Mid prices (with small random walk)
trade_mids = np.array([pair_mids[i] for i in pair_indices])
trade_mids *= (1 + np.random.normal(0, 0.002, N))

# Pip values
trade_pips = np.array([pair_pips[i] for i in pair_indices])
trade_base_spreads = np.array([pair_base_spreads[i] for i in pair_indices])
trade_pair_names = np.array([pair_names[i] for i in pair_indices])

# Toxicity values
toxicity_values = trade_clients['toxicity_true'].values.astype(float)

# Spread quoted
spreads_quoted = np.round(
    trade_base_spreads * (1 + toxicity_values * 1.5) * vol_multipliers, 2
)

# Market moves after trade (THE KEY PART)
# Toxic clients → market moves in their direction
# direction: 1 = client bought, so market moving up = bad for us

noise_1m = np.random.normal(0, 0.5, N)
noise_5m = np.random.normal(0, 1.0, N)
noise_30m = np.random.normal(0, 2.0, N)

toxic_signal_1m = toxicity_values * directions * np.abs(np.random.normal(0.5, 0.3, N))
toxic_signal_5m = toxicity_values * directions * np.abs(np.random.normal(1.2, 0.5, N))
toxic_signal_30m = toxicity_values * directions * np.abs(np.random.normal(2.0, 0.8, N))

market_move_1m = np.round(noise_1m + toxic_signal_1m, 2)
market_move_5m = np.round(noise_5m + toxic_signal_5m, 2)
market_move_30m = np.round(noise_30m + toxic_signal_30m, 2)

# Our P&L (spread earned minus adverse market move)
our_pnl_1m = np.round(spreads_quoted / 2 - market_move_1m, 2)
our_pnl_5m = np.round(spreads_quoted / 2 - market_move_5m, 2)
our_pnl_30m = np.round(spreads_quoted / 2 - market_move_30m, 2)

# Fill prices
fill_prices = np.where(
    directions == 1,
    trade_mids + (spreads_quoted / 2) * trade_pips,
    trade_mids - (spreads_quoted / 2) * trade_pips
)

# ============================================================
# 4. BUILD DATAFRAME
# ============================================================

df = pd.DataFrame({
    'trade_id': range(1, N + 1),
    'timestamp': timestamps,
    'client_id': trade_clients['id'].values,
    'client_type': trade_clients['type'].values,
    'pair': trade_pair_names,
    'direction': direction_labels,
    'amount_millions': sizes,
    'mid_price': np.round(trade_mids, 5),
    'spread_quoted': spreads_quoted,
    'fill_price': np.round(fill_prices, 5),
    'hour': hours,
    'vol_regime': vol_regimes,
    'vol_multiplier': vol_multipliers,
    'market_move_1min': market_move_1m,
    'market_move_5min': market_move_5m,
    'market_move_30min': market_move_30m,
    'our_pnl_1min': our_pnl_1m,
    'our_pnl_5min': our_pnl_5m,
    'our_pnl_30min': our_pnl_30m,
})

# ============================================================
# 5. SAVE
# ============================================================

script_dir = os.path.dirname(os.path.abspath(__file__))
df.to_csv(os.path.join(script_dir, 'trade_history.csv'), index=False)
clients.to_csv(os.path.join(script_dir, 'client_profiles.csv'), index=False)

# ============================================================
# 6. PRINT SUMMARY
# ============================================================

print(f"\n  ✅ Generated {len(df)} trades")
print(f"  Date range: {df['timestamp'].min().date()} to {df['timestamp'].max().date()}")
print(f"\n  Saved: trade_history.csv")
print(f"  Saved: client_profiles.csv")

print(f"\n{'='*60}")
print(f"  TRADES BY CLIENT TYPE")
print(f"{'='*60}")
type_summary = df.groupby('client_type').agg(
    trades=('trade_id', 'count'),
    avg_size_M=('amount_millions', 'mean'),
    avg_spread=('spread_quoted', 'mean'),
    avg_pnl_5m=('our_pnl_5min', 'mean'),
).round(2)
print(type_summary.to_string())

print(f"\n{'='*60}")
print(f"  TRADES BY CLIENT (Top 10 by volume)")
print(f"{'='*60}")
client_summary = df.groupby(['client_id', 'client_type']).agg(
    trades=('trade_id', 'count'),
    avg_size_M=('amount_millions', 'mean'),
    avg_spread=('spread_quoted', 'mean'),
    avg_move_5m=('market_move_5min', 'mean'),
    avg_pnl_5m=('our_pnl_5min', 'mean'),
).round(2).sort_values('trades', ascending=False).head(10)
print(client_summary.to_string())

print(f"\n{'='*60}")
print(f"  TRADES BY PAIR")
print(f"{'='*60}")
pair_summary = df.groupby('pair').agg(
    trades=('trade_id', 'count'),
    avg_spread=('spread_quoted', 'mean'),
    avg_pnl_5m=('our_pnl_5min', 'mean'),
).round(2)
print(pair_summary.to_string())

print(f"\n{'='*60}")
print(f"  SAMPLE TRADES (first 10)")
print(f"{'='*60}")
sample_cols = ['timestamp', 'client_id', 'pair', 'direction',
               'amount_millions', 'spread_quoted', 'market_move_5min', 'our_pnl_5min']
print(df[sample_cols].head(10).to_string())

print(f"\n✅ Data generation complete. Run toxicity_engine.py next.")