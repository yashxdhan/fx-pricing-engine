# ============================================================
# FX PRICING ENGINE — TOXICITY ENGINE
# Analyzes client flow and scores counterparty toxicity
# Author: Yashodhan Sharma
# ============================================================

import numpy as np
import pandas as pd
import os

# ============================================================
# 1. LOAD TRADE HISTORY
# ============================================================

script_dir = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(script_dir, 'trade_history.csv'))

print("=" * 60)
print("  FX PRICING ENGINE — TOXICITY ENGINE")
print("=" * 60)
print(f"\n  Loaded {len(df)} trades")
print(f"  Unique clients: {df['client_id'].nunique()}")

# ============================================================
# 2. CALCULATE TOXICITY METRICS PER CLIENT
# ============================================================

def analyze_client(client_trades):
    """Analyze a single client's flow toxicity"""

    n_trades = len(client_trades)

    if n_trades == 0:
        return None

    # --- Core Toxicity Metrics ---

    # Average market move after trade (in pips, from our perspective)
    # Positive = market moved in client's direction = BAD for us
    avg_move_1m = client_trades['market_move_1min'].mean()
    avg_move_5m = client_trades['market_move_5min'].mean()
    avg_move_30m = client_trades['market_move_30min'].mean()

    # Our P&L per trade
    avg_pnl_1m = client_trades['our_pnl_1min'].mean()
    avg_pnl_5m = client_trades['our_pnl_5min'].mean()
    avg_pnl_30m = client_trades['our_pnl_30min'].mean()

    # Total P&L
    total_pnl_5m = client_trades['our_pnl_5min'].sum()

    # Win rate (how often do we make money on this client?)
    win_rate = (client_trades['our_pnl_5min'] > 0).mean()

    # Consistency of toxicity (std of market moves)
    # Low std + high mean = consistently toxic = WORST
    move_std = client_trades['market_move_5min'].std()
    consistency = 1 - min(move_std / (abs(avg_move_5m) + 0.01), 1)
    consistency = max(0, consistency)

    # Average spread quoted
    avg_spread = client_trades['spread_quoted'].mean()

    # Average size
    avg_size = client_trades['amount_millions'].mean()

    # --- Calculate Toxicity Score (0-100) ---

    # Component 1: Average adverse move (5min) — 40% weight
    # Scale: 0 pips = 0, 3+ pips = 100
    move_score = min(max(avg_move_5m / 3.0, 0), 1) * 100

    # Component 2: Win rate — 25% weight
    # Scale: 80%+ win rate = 0, 20% win rate = 100
    winrate_score = min(max((0.8 - win_rate) / 0.6, 0), 1) * 100

    # Component 3: Average P&L — 20% weight
    # Scale: +1 pip = 0, -2 pips = 100
    pnl_score = min(max(-avg_pnl_5m / 2.0, 0), 1) * 100

    # Component 4: Consistency — 15% weight
    consistency_score = consistency * 100

    # Weighted total
    toxicity_score = (
        0.40 * move_score +
        0.25 * winrate_score +
        0.20 * pnl_score +
        0.15 * consistency_score
    )

    toxicity_score = round(min(max(toxicity_score, 0), 100), 1)

    # --- Risk Category ---
    if toxicity_score >= 80:
        risk_category = 'TOXIC'
        recommendation = 'WIDEN +2.5 pips or REJECT'
    elif toxicity_score >= 60:
        risk_category = 'HIGH RISK'
        recommendation = 'WIDEN +1.5 pips'
    elif toxicity_score >= 40:
        risk_category = 'MEDIUM RISK'
        recommendation = 'WIDEN +0.8 pips'
    elif toxicity_score >= 20:
        risk_category = 'LOW RISK'
        recommendation = 'WIDEN +0.3 pips'
    else:
        risk_category = 'SAFE'
        recommendation = 'QUOTE TIGHT — valuable flow'

    return {
        'client_id': client_trades['client_id'].iloc[0],
        'client_type': client_trades['client_type'].iloc[0],
        'total_trades': n_trades,
        'avg_size_M': round(avg_size, 1),
        'avg_spread_quoted': round(avg_spread, 2),
        'avg_move_1min': round(avg_move_1m, 2),
        'avg_move_5min': round(avg_move_5m, 2),
        'avg_move_30min': round(avg_move_30m, 2),
        'avg_pnl_1min': round(avg_pnl_1m, 2),
        'avg_pnl_5min': round(avg_pnl_5m, 2),
        'avg_pnl_30min': round(avg_pnl_30m, 2),
        'total_pnl_5min': round(total_pnl_5m, 2),
        'win_rate': round(win_rate, 3),
        'move_consistency': round(consistency, 3),
        'toxicity_score': toxicity_score,
        'risk_category': risk_category,
        'recommendation': recommendation,
    }


# ============================================================
# 3. ANALYZE ALL CLIENTS
# ============================================================

print(f"\n  Analyzing {df['client_id'].nunique()} clients...\n")

results = []
for client_id, client_trades in df.groupby('client_id'):
    result = analyze_client(client_trades)
    if result:
        results.append(result)

toxicity_df = pd.DataFrame(results)
toxicity_df = toxicity_df.sort_values('toxicity_score', ascending=False).reset_index(drop=True)

# ============================================================
# 4. PRINT TOXICITY LEADERBOARD
# ============================================================

print("=" * 90)
print("  TOXICITY LEADERBOARD — ALL CLIENTS (Most Toxic First)")
print("=" * 90)
print(f"{'Rank':<5} {'Client':<22} {'Type':<16} {'Trades':<8} {'Score':<8} {'Risk':<14} {'Avg Move 5m':<13} {'Win Rate':<10} {'Total P&L'}")
print("-" * 90)

for i, row in toxicity_df.iterrows():
    rank = i + 1

    # Color indicator
    if row['toxicity_score'] >= 80:
        indicator = '🔴'
    elif row['toxicity_score'] >= 60:
        indicator = '🟠'
    elif row['toxicity_score'] >= 40:
        indicator = '🟡'
    elif row['toxicity_score'] >= 20:
        indicator = '🟢'
    else:
        indicator = '🟢'

    print(f"{rank:<5} {row['client_id']:<22} {row['client_type']:<16} "
          f"{row['total_trades']:<8} {row['toxicity_score']:<8} "
          f"{row['risk_category']:<14} {row['avg_move_5min']:<13} "
          f"{row['win_rate']:<10} {row['total_pnl_5min']}")

# ============================================================
# 5. DETAILED CLIENT REPORTS — TOP 3 TOXIC + TOP 3 SAFE
# ============================================================

print(f"\n\n{'='*60}")
print(f"  DETAILED REPORTS — 3 MOST TOXIC CLIENTS")
print(f"{'='*60}")

for i in range(min(3, len(toxicity_df))):
    row = toxicity_df.iloc[i]
    print(f"""
╔══════════════════════════════════════════════════════╗
  CLIENT: {row['client_id']}
  TYPE:   {row['client_type']}
╠══════════════════════════════════════════════════════╣
  TOXICITY SCORE:    {row['toxicity_score']}/100
  RISK CATEGORY:     {row['risk_category']}
  
  Total Trades:      {row['total_trades']}
  Avg Size:          {row['avg_size_M']}M
  Avg Spread Quoted: {row['avg_spread_quoted']} pips
  
  Market Move After Trade:
    1 minute:        {row['avg_move_1min']} pips (against us)
    5 minutes:       {row['avg_move_5min']} pips (against us)
    30 minutes:      {row['avg_move_30min']} pips (against us)
  
  Our Performance:
    Win Rate:        {row['win_rate']*100:.1f}%
    Avg P&L (5min):  {row['avg_pnl_5min']} pips per trade
    Total P&L:       {row['total_pnl_5min']} pips
  
  RECOMMENDATION:    {row['recommendation']}
╚══════════════════════════════════════════════════════╝""")

print(f"\n{'='*60}")
print(f"  DETAILED REPORTS — 3 SAFEST CLIENTS")
print(f"{'='*60}")

for i in range(min(3, len(toxicity_df))):
    row = toxicity_df.iloc[len(toxicity_df) - 1 - i]
    print(f"""
╔══════════════════════════════════════════════════════╗
  CLIENT: {row['client_id']}
  TYPE:   {row['client_type']}
╠══════════════════════════════════════════════════════╣
  TOXICITY SCORE:    {row['toxicity_score']}/100
  RISK CATEGORY:     {row['risk_category']}
  
  Total Trades:      {row['total_trades']}
  Avg Size:          {row['avg_size_M']}M
  Avg Spread Quoted: {row['avg_spread_quoted']} pips
  
  Market Move After Trade:
    1 minute:        {row['avg_move_1min']} pips
    5 minutes:       {row['avg_move_5min']} pips
    30 minutes:      {row['avg_move_30min']} pips
  
  Our Performance:
    Win Rate:        {row['win_rate']*100:.1f}%
    Avg P&L (5min):  {row['avg_pnl_5min']} pips per trade
    Total P&L:       {row['total_pnl_5min']} pips
  
  RECOMMENDATION:    {row['recommendation']}
╚══════════════════════════════════════════════════════╝""")

# ============================================================
# 6. SUMMARY BY CLIENT TYPE
# ============================================================

print(f"\n{'='*60}")
print(f"  TOXICITY BY CLIENT TYPE")
print(f"{'='*60}")

type_summary = toxicity_df.groupby('client_type').agg(
    clients=('client_id', 'count'),
    avg_toxicity=('toxicity_score', 'mean'),
    avg_move_5m=('avg_move_5min', 'mean'),
    avg_win_rate=('win_rate', 'mean'),
    total_pnl=('total_pnl_5min', 'sum'),
).round(2).sort_values('avg_toxicity', ascending=False)

print(type_summary.to_string())

# ============================================================
# 7. PAIR-LEVEL TOXICITY PER CLIENT
# ============================================================

print(f"\n{'='*60}")
print(f"  TOP 5 MOST TOXIC CLIENT-PAIR COMBINATIONS")
print(f"{'='*60}")

pair_toxicity = df.groupby(['client_id', 'pair']).agg(
    trades=('trade_id', 'count'),
    avg_move_5m=('market_move_5min', 'mean'),
    avg_pnl_5m=('our_pnl_5min', 'mean'),
    total_pnl=('our_pnl_5min', 'sum'),
).round(2)

# Filter to clients with at least 20 trades in that pair
pair_toxicity = pair_toxicity[pair_toxicity['trades'] >= 20]
pair_toxicity = pair_toxicity.sort_values('avg_pnl_5m', ascending=True).head(5)

print(pair_toxicity.to_string())

# ============================================================
# 8. SAVE TOXICITY PROFILES
# ============================================================

toxicity_df.to_csv(os.path.join(script_dir, 'toxicity_profiles.csv'), index=False)
print(f"\n  Saved: toxicity_profiles.csv")

print(f"\n✅ Toxicity analysis complete. Run pricing_engine.py next.")