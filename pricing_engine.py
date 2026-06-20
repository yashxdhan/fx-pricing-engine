# ============================================================
# FX PRICING ENGINE — CORE PRICING ENGINE
# Generates optimized quotes based on client toxicity,
# market conditions, inventory, and trade size
# Author: Yashodhan Sharma
# ============================================================

import numpy as np
import pandas as pd
import os

# ============================================================
# 1. LOAD DATA
# ============================================================

script_dir = os.path.dirname(os.path.abspath(__file__))
trade_history = pd.read_csv(os.path.join(script_dir, 'trade_history.csv'))
toxicity_profiles = pd.read_csv(os.path.join(script_dir, 'toxicity_profiles.csv'))

print("=" * 60)
print("  FX PRICING ENGINE — CORE PRICER")
print("=" * 60)
print(f"\n  Loaded {len(toxicity_profiles)} client profiles")

# ============================================================
# 2. PAIR CONFIGURATION
# ============================================================

PAIR_CONFIG = {
    'EURUSD': {'pip': 0.0001, 'base_spread': 0.8, 'pip_value_per_M': 100},
    'GBPUSD': {'pip': 0.0001, 'base_spread': 1.0, 'pip_value_per_M': 100},
    'USDJPY': {'pip': 0.01,   'base_spread': 0.8, 'pip_value_per_M': 67},
    'AUDUSD': {'pip': 0.0001, 'base_spread': 1.2, 'pip_value_per_M': 100},
    'USDCHF': {'pip': 0.0001, 'base_spread': 1.0, 'pip_value_per_M': 100},
}

# ============================================================
# 3. SPREAD ADJUSTMENT FUNCTIONS
# ============================================================

def get_toxicity_adjustment(toxicity_score):
    """Wider spread for toxic clients"""
    if toxicity_score >= 80:
        adjustment = 2.5
        label = "TOXIC — maximum widening"
    elif toxicity_score >= 60:
        adjustment = 1.5
        label = "HIGH RISK — significant widening"
    elif toxicity_score >= 40:
        adjustment = 0.8
        label = "MEDIUM RISK — moderate widening"
    elif toxicity_score >= 20:
        adjustment = 0.3
        label = "LOW RISK — slight widening"
    else:
        adjustment = 0.0
        label = "SAFE — no adjustment needed"

    return adjustment, label


def get_volatility_adjustment(current_vol):
    """Wider spread in volatile markets"""
    if current_vol >= 25:
        adjustment = 3.0
        label = "CRISIS — extreme widening"
    elif current_vol >= 15:
        adjustment = 1.5
        label = "HIGH VOL — significant widening"
    elif current_vol >= 10:
        adjustment = 0.8
        label = "ELEVATED VOL — moderate widening"
    elif current_vol >= 5:
        adjustment = 0.3
        label = "NORMAL VOL — slight widening"
    else:
        adjustment = 0.0
        label = "LOW VOL — no adjustment"

    return adjustment, label


def get_size_adjustment(amount_millions):
    """Wider spread for larger trades"""
    if amount_millions >= 100:
        adjustment = 2.0
        label = "VERY LARGE — major widening"
    elif amount_millions >= 50:
        adjustment = 1.0
        label = "LARGE — significant widening"
    elif amount_millions >= 25:
        adjustment = 0.5
        label = "MEDIUM-LARGE — moderate widening"
    elif amount_millions >= 5:
        adjustment = 0.2
        label = "STANDARD — slight widening"
    else:
        adjustment = 0.0
        label = "SMALL — no adjustment"

    return adjustment, label


def get_time_adjustment(hour):
    """Wider spread during illiquid hours"""
    if 7 <= hour <= 11:
        adjustment = 0.0
        label = "LONDON MORNING — peak liquidity"
    elif 12 <= hour <= 16:
        adjustment = 0.0
        label = "LONDON/NY OVERLAP — peak liquidity"
    elif 16 < hour <= 20:
        adjustment = 0.3
        label = "NY AFTERNOON — reduced liquidity"
    elif 5 <= hour < 7:
        adjustment = 0.5
        label = "EARLY EUROPE — building liquidity"
    else:
        adjustment = 0.8
        label = "ASIA SESSION — low liquidity"

    return adjustment, label


def get_inventory_skew(current_inventory_M, direction, amount_M, position_limit_M):
    """
    Skew the price based on our current inventory.
    
    If we're long and client BUYS (we sell) → reduces our risk → encourage → negative skew
    If we're long and client SELLS (we buy more) → increases risk → discourage → positive skew
    """
    # How full is our position relative to limit?
    utilization = abs(current_inventory_M) / position_limit_M if position_limit_M > 0 else 0

    # Base skew intensity (scales with utilization)
    skew_intensity = 0.1 + 0.4 * utilization  # 0.1 to 0.5 pips

    if current_inventory_M > 0:  # We are LONG
        if direction == 'BUY':
            # Client buys, we sell → REDUCES our long → GOOD → encourage
            skew = -skew_intensity
            label = f"FAVORABLE — client reduces our long position"
            risk_impact = "REDUCES"
        else:
            # Client sells, we buy more → INCREASES our long → BAD → discourage
            skew = +skew_intensity
            label = f"UNFAVORABLE — client increases our long position"
            risk_impact = "INCREASES"

    elif current_inventory_M < 0:  # We are SHORT
        if direction == 'SELL':
            # Client sells, we buy → REDUCES our short → GOOD → encourage
            skew = -skew_intensity
            label = f"FAVORABLE — client reduces our short position"
            risk_impact = "REDUCES"
        else:
            # Client buys, we sell more → INCREASES our short → BAD → discourage
            skew = +skew_intensity
            label = f"UNFAVORABLE — client increases our short position"
            risk_impact = "INCREASES"
    else:
        skew = 0.0
        label = "NEUTRAL — no existing position"
        risk_impact = "NEUTRAL"

    # New inventory after trade
    trade_sign = 1 if direction == 'SELL' else -1  # If client buys, we sell (negative)
    # Wait — if client BUYS, we SELL to them, so our inventory decreases
    # If client SELLS, we BUY from them, so our inventory increases
    if direction == 'BUY':
        new_inventory = current_inventory_M - amount_M
    else:
        new_inventory = current_inventory_M + amount_M

    return round(skew, 2), label, risk_impact, new_inventory


# ============================================================
# 4. MAIN PRICING FUNCTION
# ============================================================

def generate_quote(client_id, pair, direction, amount_M,
                   current_mid, current_vol, hour,
                   current_inventory_M, position_limit_M):
    """
    Generate an optimized FX quote.
    
    Parameters:
        client_id:          str — who is requesting
        pair:               str — e.g. 'EURUSD'
        direction:          str — 'BUY' or 'SELL' (client's direction)
        amount_M:           float — trade size in millions
        current_mid:        float — current mid market price
        current_vol:        float — current annualized volatility (%)
        hour:               int — hour of day (UTC)
        current_inventory_M: float — our current position in millions (+ = long)
        position_limit_M:   float — max position allowed
    
    Returns:
        dict with full quote breakdown
    """

    # Get pair config
    pair_config = PAIR_CONFIG.get(pair)
    if pair_config is None:
        return {'error': f'Unknown pair: {pair}'}

    pip = pair_config['pip']
    base_spread = pair_config['base_spread']

    # Get client profile
    client_profile = toxicity_profiles[toxicity_profiles['client_id'] == client_id]

    if len(client_profile) == 0:
        # Unknown client — treat as medium risk
        toxicity_score = 50.0
        client_type = 'Unknown'
        client_trades = 0
        client_win_rate = 0.5
        client_avg_pnl = 0.0
        client_avg_move = 0.0
    else:
        client_profile = client_profile.iloc[0]
        toxicity_score = client_profile['toxicity_score']
        client_type = client_profile['client_type']
        client_trades = client_profile['total_trades']
        client_win_rate = client_profile['win_rate']
        client_avg_pnl = client_profile['avg_pnl_5min']
        client_avg_move = client_profile['avg_move_5min']

    # --- Calculate each adjustment ---
    tox_adj, tox_label = get_toxicity_adjustment(toxicity_score)
    vol_adj, vol_label = get_volatility_adjustment(current_vol)
    size_adj, size_label = get_size_adjustment(amount_M)
    time_adj, time_label = get_time_adjustment(hour)
    inv_skew, inv_label, risk_impact, new_inventory = get_inventory_skew(
        current_inventory_M, direction, amount_M, position_limit_M
    )

    # --- Total spread ---
    total_spread = base_spread + tox_adj + vol_adj + size_adj + time_adj

    # --- Calculate bid and ask ---
    half_spread = total_spread / 2

    # Apply inventory skew (shifts both bid and ask)
    bid = current_mid - (half_spread * pip) + (inv_skew * pip)
    ask = current_mid + (half_spread * pip) + (inv_skew * pip)

    # Fill price (what the client actually gets)
    if direction == 'BUY':
        fill_price = ask
    else:
        fill_price = bid

    # --- Expected P&L ---
    # Based on historical data for this client
    expected_pnl_pips = half_spread - client_avg_move
    expected_pnl_dollars = expected_pnl_pips * pip * amount_M * 1_000_000 / pip

    # --- Build result ---
    quote = {
        # Client info
        'client_id': client_id,
        'client_type': client_type,
        'toxicity_score': toxicity_score,
        'client_total_trades': client_trades,
        'client_win_rate': client_win_rate,
        'client_avg_pnl_5m': client_avg_pnl,
        'client_avg_move_5m': client_avg_move,

        # Trade details
        'pair': pair,
        'direction': direction,
        'amount_M': amount_M,
        'hour': hour,

        # Market
        'current_mid': current_mid,
        'current_vol': current_vol,

        # Quote
        'bid': round(bid, 5),
        'ask': round(ask, 5),
        'fill_price': round(fill_price, 5),
        'total_spread': round(total_spread, 2),

        # Breakdown
        'base_spread': base_spread,
        'toxicity_adjustment': tox_adj,
        'toxicity_label': tox_label,
        'volatility_adjustment': vol_adj,
        'volatility_label': vol_label,
        'size_adjustment': size_adj,
        'size_label': size_label,
        'time_adjustment': time_adj,
        'time_label': time_label,
        'inventory_skew': inv_skew,
        'inventory_label': inv_label,

        # Inventory
        'current_inventory_M': current_inventory_M,
        'new_inventory_M': new_inventory,
        'risk_impact': risk_impact,
        'position_limit_M': position_limit_M,

        # Expected outcome
        'expected_pnl_pips': round(expected_pnl_pips, 2),
    }

    return quote


# ============================================================
# 5. DISPLAY FUNCTION
# ============================================================

def display_quote(quote):
    """Pretty print a quote"""

    # Warning flags
    warnings = []
    if quote['toxicity_score'] >= 80:
        warnings.append("⚠️  TOXIC CLIENT — consider rejecting")
    if quote['risk_impact'] == 'INCREASES':
        warnings.append("⚠️  TRADE INCREASES INVENTORY RISK")
    if abs(quote['new_inventory_M']) > quote['position_limit_M'] * 0.8:
        warnings.append("⚠️  APPROACHING POSITION LIMIT")
    if quote['expected_pnl_pips'] < 0:
        warnings.append("⚠️  NEGATIVE EXPECTED P&L")

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║                    FX QUOTE — {quote['pair']:<30}     ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Client:          {quote['client_id']:<40} ║
║  Client Type:     {quote['client_type']:<40} ║
║  Toxicity Score:  {quote['toxicity_score']}/100{' ':<35}║
║                                                              ║
║  Direction:       Client {quote['direction']+'S':<39} ║
║  Amount:          {quote['amount_M']}M{' ':<43}║
║  Time:            {quote['hour']:02d}:00 UTC{' ':<38}║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Market Mid:      {quote['current_mid']:<40} ║
║                                                              ║
║  ┌──────────────────────────────────────────────────────┐    ║
║  │                                                      │    ║
║  │   BID:    {quote['bid']:<43}│    ║
║  │   ASK:    {quote['ask']:<43}│    ║
║  │   SPREAD: {quote['total_spread']} pips{' ':<38}│    ║
║  │   SKEW:   {quote['inventory_skew']} pips{' ':<38}│    ║
║  │   FILL:   {quote['fill_price']:<43}│    ║
║  │                                                      │    ║
║  └──────────────────────────────────────────────────────┘    ║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║  SPREAD BREAKDOWN:                                           ║
║                                                              ║
║    Base spread:          {quote['base_spread']:<5} pips                            ║
║    Toxicity adjustment:  +{quote['toxicity_adjustment']:<4} pips  ({quote['toxicity_label']:<30})║
║    Volatility adjustment:+{quote['volatility_adjustment']:<4} pips  ({quote['volatility_label']:<30})║
║    Size adjustment:      +{quote['size_adjustment']:<4} pips  ({quote['size_label']:<30})║
║    Time adjustment:      +{quote['time_adjustment']:<4} pips  ({quote['time_label']:<30})║
║    ─────────────────────────────────                         ║
║    Total spread:         {quote['total_spread']:<5} pips                            ║
║    Inventory skew:       {quote['inventory_skew']:<5} pips                            ║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║  INVENTORY IMPACT:                                           ║
║                                                              ║
║    Current position:     {quote['current_inventory_M']}M{' ':<38}║
║    After this trade:     {quote['new_inventory_M']}M{' ':<38}║
║    Risk impact:          {quote['risk_impact']:<40}║
║    {quote['inventory_label']:<56}║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║  CLIENT HISTORY:                                             ║
║                                                              ║
║    Total trades:         {quote['client_total_trades']:<36}║
║    Our win rate:         {quote['client_win_rate']*100:.1f}%{' ':<35}║
║    Avg P&L (5min):       {quote['client_avg_pnl_5m']} pips{' ':<32}║
║    Avg market move:      {quote['client_avg_move_5m']} pips (against us){' ':<18}║
║    Expected P&L:         {quote['expected_pnl_pips']} pips{' ':<32}║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝""")

    if warnings:
        print("  WARNINGS:")
        for w in warnings:
            print(f"    {w}")
        print()


# ============================================================
# 6. DEMO — GENERATE SAMPLE QUOTES
# ============================================================

print(f"\n{'='*60}")
print(f"  DEMO: SAME TRADE, DIFFERENT CLIENTS")
print(f"{'='*60}")
print(f"  Scenario: 10M EURUSD BUY, London morning, normal vol")
print(f"  Current inventory: +5M EURUSD (slightly long)")

# Quote for a safe corporate
quote1 = generate_quote(
    client_id='BMW_Treasury',
    pair='EURUSD',
    direction='BUY',
    amount_M=10,
    current_mid=1.08450,
    current_vol=7.0,
    hour=10,
    current_inventory_M=5,
    position_limit_M=50
)
display_quote(quote1)

# Quote for a toxic hedge fund
quote2 = generate_quote(
    client_id='Citadel',
    pair='EURUSD',
    direction='BUY',
    amount_M=10,
    current_mid=1.08450,
    current_vol=7.0,
    hour=10,
    current_inventory_M=5,
    position_limit_M=50
)
display_quote(quote2)

# ============================================================
# 7. DEMO — SAME CLIENT, DIFFERENT CONDITIONS
# ============================================================

print(f"\n{'='*60}")
print(f"  DEMO: SAME CLIENT, DIFFERENT CONDITIONS")
print(f"{'='*60}")
print(f"  Client: BlackRock")
print(f"  Trade: 25M EURUSD BUY")

# Normal conditions
quote3 = generate_quote(
    client_id='BlackRock',
    pair='EURUSD',
    direction='BUY',
    amount_M=25,
    current_mid=1.08450,
    current_vol=7.0,
    hour=14,
    current_inventory_M=0,
    position_limit_M=50
)
print(f"\n  --- Scenario A: Normal vol, London/NY overlap, flat inventory ---")
display_quote(quote3)

# Crisis conditions
quote4 = generate_quote(
    client_id='BlackRock',
    pair='EURUSD',
    direction='BUY',
    amount_M=25,
    current_mid=1.08450,
    current_vol=30.0,
    hour=3,
    current_inventory_M=40,
    position_limit_M=50
)
print(f"\n  --- Scenario B: Crisis vol, Asia session, near position limit ---")
display_quote(quote4)

# ============================================================
# 8. DEMO — INVENTORY SKEW EFFECT
# ============================================================

print(f"\n{'='*60}")
print(f"  DEMO: INVENTORY SKEW EFFECT")
print(f"{'='*60}")
print(f"  Client: Vanguard | 15M EURUSD")
print(f"  Showing how quote changes based on our inventory\n")

inventories = [-30, -15, 0, 15, 30]

print(f"  {'Inventory':<12} {'Bid':<12} {'Ask':<12} {'Spread':<10} {'Skew':<10} {'Impact'}")
print(f"  {'-'*70}")

for inv in inventories:
    q = generate_quote(
        client_id='Vanguard',
        pair='EURUSD',
        direction='BUY',
        amount_M=15,
        current_mid=1.08450,
        current_vol=7.0,
        hour=10,
        current_inventory_M=inv,
        position_limit_M=50
    )
    print(f"  {inv:>+4}M{'':8} {q['bid']:<12} {q['ask']:<12} {q['total_spread']:<10} {q['inventory_skew']:>+5}{'':5} {q['risk_impact']}")

# ============================================================
# 9. COMPARISON TABLE — ALL CLIENTS
# ============================================================

print(f"\n\n{'='*60}")
print(f"  ALL CLIENTS: 10M EURUSD BUY — SPREAD COMPARISON")
print(f"{'='*60}")
print(f"\n  {'Client':<22} {'Type':<16} {'Toxicity':<10} {'Spread':<10} {'Expected P&L'}")
print(f"  {'-'*70}")

all_quotes = []
for _, client in toxicity_profiles.iterrows():
    q = generate_quote(
        client_id=client['client_id'],
        pair='EURUSD',
        direction='BUY',
        amount_M=10,
        current_mid=1.08450,
        current_vol=7.0,
        hour=10,
        current_inventory_M=0,
        position_limit_M=50
    )
    all_quotes.append(q)
    print(f"  {q['client_id']:<22} {q['client_type']:<16} {q['toxicity_score']:<10} "
          f"{q['total_spread']:<10} {q['expected_pnl_pips']}")

print(f"\n✅ Pricing engine complete. Run main.py next.")