# ============================================================
# FX PRICING ENGINE — MAIN DASHBOARD
# Ties everything together with visualizations
# Author: Yashodhan Sharma
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os

# ============================================================
# 1. LOAD ALL DATA
# ============================================================

script_dir = os.path.dirname(os.path.abspath(__file__))
trades = pd.read_csv(os.path.join(script_dir, 'trade_history.csv'))
toxicity = pd.read_csv(os.path.join(script_dir, 'toxicity_profiles.csv'))

print("=" * 60)
print("  FX CLIENT-ADAPTIVE PRICING ENGINE")
print("  Dashboard & Analytics")
print("=" * 60)
print(f"\n  Trade history:     {len(trades)} trades")
print(f"  Client profiles:   {len(toxicity)} clients")

# ============================================================
# 2. REVENUE ANALYSIS
# ============================================================

print(f"\n\n{'='*60}")
print(f"  REVENUE ANALYSIS")
print(f"{'='*60}")

client_revenue = trades.groupby(['client_id', 'client_type']).agg(
    trades=('trade_id', 'count'),
    total_pnl=('our_pnl_5min', 'sum'),
    avg_pnl=('our_pnl_5min', 'mean'),
    total_spread_earned=('spread_quoted', lambda x: (x / 2).sum()),
    avg_move_against=('market_move_5min', 'mean'),
).round(2)

client_revenue = client_revenue.sort_values('total_pnl', ascending=True)

print(f"\n  P&L BY CLIENT (worst to best):")
print(f"  {'Client':<22} {'Type':<16} {'Trades':<8} {'Total P&L':<12} {'Avg P&L':<10} {'Verdict'}")
print(f"  {'-'*80}")

for (client_id, client_type), row in client_revenue.iterrows():
    verdict = "PROFITABLE" if row['total_pnl'] > 0 else "LOSING"
    print(f"  {client_id:<22} {client_type:<16} {row['trades']:<8} "
          f"{row['total_pnl']:<12} {row['avg_pnl']:<10} {verdict}")

total_pnl = client_revenue['total_pnl'].sum()
print(f"\n  TOTAL BOOK P&L: {total_pnl:.2f} pips")

print(f"\n  P&L BY CLIENT TYPE:")
type_revenue = trades.groupby('client_type').agg(
    trades=('trade_id', 'count'),
    total_pnl=('our_pnl_5min', 'sum'),
    avg_pnl=('our_pnl_5min', 'mean'),
).round(2).sort_values('total_pnl')
print(type_revenue.to_string())

# ============================================================
# 3. SPREAD EFFICIENCY ANALYSIS
# ============================================================

print(f"\n\n{'='*60}")
print(f"  SPREAD EFFICIENCY — ARE WE CHARGING ENOUGH?")
print(f"{'='*60}")

spread_analysis = trades.groupby('client_id').agg(
    avg_half_spread=('spread_quoted', lambda x: (x / 2).mean()),
    avg_adverse_move=('market_move_5min', 'mean'),
    avg_pnl=('our_pnl_5min', 'mean'),
).round(3)

spread_analysis['spread_sufficient'] = spread_analysis['avg_pnl'] > 0
spread_analysis['shortfall'] = np.where(
    spread_analysis['avg_pnl'] < 0,
    -spread_analysis['avg_pnl'],
    0
).round(3)

spread_analysis = spread_analysis.join(
    toxicity.set_index('client_id')[['toxicity_score', 'client_type', 'recommendation']]
)

print(f"\n  {'Client':<22} {'Half Spread':<13} {'Adv. Move':<12} {'Net P&L':<10} {'Sufficient?':<13} {'Need Extra'}")
print(f"  {'-'*85}")

for client_id, row in spread_analysis.sort_values('avg_pnl').iterrows():
    sufficient = "YES" if row['spread_sufficient'] else "NO"
    extra = f"+{row['shortfall']:.2f} pips" if row['shortfall'] > 0 else "—"
    print(f"  {client_id:<22} {row['avg_half_spread']:<13} {row['avg_adverse_move']:<12} "
          f"{row['avg_pnl']:<10} {sufficient:<13} {extra}")

# ============================================================
# 4. TIME OF DAY ANALYSIS
# ============================================================

print(f"\n\n{'='*60}")
print(f"  TIME OF DAY ANALYSIS")
print(f"{'='*60}")

trades['hour'] = pd.to_datetime(trades['timestamp']).dt.hour

hourly = trades.groupby('hour').agg(
    trades=('trade_id', 'count'),
    avg_spread=('spread_quoted', 'mean'),
    avg_pnl=('our_pnl_5min', 'mean'),
    avg_move=('market_move_5min', 'mean'),
).round(3)

def get_session(hour):
    if 7 <= hour <= 11:
        return 'London AM'
    elif 12 <= hour <= 16:
        return 'LDN/NY'
    elif 16 < hour <= 20:
        return 'NY PM'
    else:
        return 'Asia'

hourly['session'] = [get_session(h) for h in hourly.index]

print(f"\n  {'Hour':<6} {'Session':<12} {'Trades':<8} {'Avg Spread':<12} {'Avg P&L':<10} {'Avg Move'}")
print(f"  {'-'*60}")
for hour, row in hourly.iterrows():
    print(f"  {hour:02d}:00  {row['session']:<12} {row['trades']:<8} "
          f"{row['avg_spread']:<12} {row['avg_pnl']:<10} {row['avg_move']:<10}")

# ============================================================
# 5. VOLATILITY REGIME ANALYSIS
# ============================================================

print(f"\n\n{'='*60}")
print(f"  VOLATILITY REGIME ANALYSIS")
print(f"{'='*60}")

vol_analysis = trades.groupby('vol_regime').agg(
    trades=('trade_id', 'count'),
    avg_spread=('spread_quoted', 'mean'),
    avg_pnl=('our_pnl_5min', 'mean'),
    total_pnl=('our_pnl_5min', 'sum'),
    avg_move=('market_move_5min', 'mean'),
).round(3)

regime_order = ['low', 'normal', 'elevated', 'high', 'crisis']
vol_analysis = vol_analysis.reindex(regime_order)

print(f"\n  {'Regime':<12} {'Trades':<8} {'Avg Spread':<12} {'Avg P&L':<10} {'Total P&L':<12} {'Profitable?'}")
print(f"  {'-'*65}")
for regime, row in vol_analysis.iterrows():
    profitable = "YES" if row['total_pnl'] > 0 else "NO"
    print(f"  {regime:<12} {row['trades']:<8} {row['avg_spread']:<12} "
          f"{row['avg_pnl']:<10} {row['total_pnl']:<12} {profitable}")

# ============================================================
# 6. OPTIMAL SPREAD RECOMMENDATIONS
# ============================================================

print(f"\n\n{'='*60}")
print(f"  OPTIMAL SPREAD RECOMMENDATIONS")
print(f"{'='*60}")
print(f"\n  Based on historical flow analysis:\n")

for _, client in toxicity.iterrows():
    client_trades = trades[trades['client_id'] == client['client_id']]
    current_avg_spread = client_trades['spread_quoted'].mean()
    current_avg_pnl = client_trades['our_pnl_5min'].mean()

    if current_avg_pnl < -0.5:
        action = f"WIDEN by +{abs(current_avg_pnl) + 0.3:.1f} pips"
        status = "XX"
    elif current_avg_pnl < 0:
        action = f"WIDEN by +{abs(current_avg_pnl) + 0.2:.1f} pips"
        status = "!!"
    elif current_avg_pnl > 1.0:
        action = f"CAN TIGHTEN by -{current_avg_pnl * 0.3:.1f} pips (win more flow)"
        status = "$$"
    else:
        action = "MAINTAIN current spread"
        status = "OK"

    print(f"  [{status}] {client['client_id']:<22} Current spread: {current_avg_spread:.2f} | "
          f"Avg P&L: {current_avg_pnl:>+.2f} | Action: {action}")

# ============================================================
# 7. VISUALIZATIONS — PAGE 1: FLOW ANALYTICS
# ============================================================

print(f"\n\n  Generating visualizations...")

colors_map = {
    'Corporate': '#2ecc71',
    'Hedge Fund': '#e74c3c',
    'Asset Manager': '#3498db',
    'Bank': '#f39c12',
    'Sovereign': '#9b59b6'
}

fig, axes = plt.subplots(3, 2, figsize=(18, 20))
fig.suptitle(
    'FX Client-Adaptive Pricing Engine — Flow Analytics\n'
    'Yashodhan Sharma',
    fontsize=16, fontweight='bold', y=1.02
)

# --- Plot 1: Toxicity Score by Client ---
ax = axes[0, 0]
tox_sorted = toxicity.sort_values('toxicity_score', ascending=True)
bar_colors = [colors_map.get(t, 'gray') for t in tox_sorted['client_type']]
ax.barh(range(len(tox_sorted)), tox_sorted['toxicity_score'].values,
        color=bar_colors, edgecolor='black', alpha=0.8)
ax.set_yticks(range(len(tox_sorted)))
ax.set_yticklabels(tox_sorted['client_id'].values, fontsize=7)
ax.set_xlabel('Toxicity Score (0-100)')
ax.set_title('Client Toxicity Scores')
ax.axvline(x=60, color='red', linestyle='--', alpha=0.5, label='High Risk')
ax.axvline(x=40, color='orange', linestyle='--', alpha=0.5, label='Medium Risk')
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3, axis='x')

# --- Plot 2: P&L by Client Type ---
ax = axes[0, 1]
type_pnl = trades.groupby('client_type')['our_pnl_5min'].sum().sort_values()
bar_colors_type = [colors_map.get(t, 'gray') for t in type_pnl.index]
type_pnl.plot(kind='barh', ax=ax, color=bar_colors_type, edgecolor='black', alpha=0.8)
ax.set_xlabel('Total P&L (pips)')
ax.set_title('Total P&L by Client Type')
ax.axvline(x=0, color='black', linewidth=0.5)
ax.grid(True, alpha=0.3, axis='x')

# --- Plot 3: Spread vs Toxicity Scatter ---
ax = axes[1, 0]
for client_type, color in colors_map.items():
    mask = toxicity['client_type'] == client_type
    if mask.any():
        ax.scatter(
            toxicity[mask]['toxicity_score'],
            toxicity[mask]['avg_spread_quoted'],
            c=color, label=client_type, s=100, edgecolors='black', alpha=0.8, zorder=3
        )
for _, row in toxicity.iterrows():
    ax.annotate(row['client_id'], (row['toxicity_score'], row['avg_spread_quoted']),
                fontsize=5, ha='center', va='bottom')
ax.set_xlabel('Toxicity Score')
ax.set_ylabel('Average Spread Quoted (pips)')
ax.set_title('Spread vs Toxicity')
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3)

# --- Plot 4: Hourly P&L Pattern ---
ax = axes[1, 1]
hourly_pnl = trades.groupby('hour')['our_pnl_5min'].mean()
colors_hourly = ['green' if p > 0 else 'red' for p in hourly_pnl.values]
ax.bar(hourly_pnl.index, hourly_pnl.values, color=colors_hourly, edgecolor='black', alpha=0.7)
ax.set_xlabel('Hour (UTC)')
ax.set_ylabel('Average P&L (pips)')
ax.set_title('Average P&L by Hour of Day')
ax.axhline(y=0, color='black', linewidth=0.5)
ax.set_xticks(range(0, 24))
ax.grid(True, alpha=0.3, axis='y')

# --- Plot 5: Market Move vs Our P&L ---
ax = axes[2, 0]
sample = trades.sample(min(2000, len(trades)), random_state=42)
scatter_colors = [colors_map.get(t, 'gray') for t in sample['client_type']]
ax.scatter(sample['market_move_5min'], sample['our_pnl_5min'],
           c=scatter_colors, alpha=0.3, s=10)
ax.set_xlabel('Market Move After Trade (pips)')
ax.set_ylabel('Our P&L (pips)')
ax.set_title('Market Move vs Our P&L')
ax.axhline(y=0, color='black', linewidth=0.5)
ax.axvline(x=0, color='black', linewidth=0.5)
ax.grid(True, alpha=0.3)
legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor=c,
                          markersize=8, label=t) for t, c in colors_map.items()]
ax.legend(handles=legend_elements, fontsize=7, loc='upper right')

# --- Plot 6: Cumulative P&L by Client Type ---
ax = axes[2, 1]
trades_sorted = trades.sort_values('timestamp')
for client_type, color in colors_map.items():
    mask = trades_sorted['client_type'] == client_type
    if mask.any():
        cumulative = trades_sorted[mask]['our_pnl_5min'].cumsum()
        ax.plot(range(len(cumulative)), cumulative.values,
                color=color, label=client_type, linewidth=1.5, alpha=0.8)
ax.set_xlabel('Trade Number')
ax.set_ylabel('Cumulative P&L (pips)')
ax.set_title('Cumulative P&L by Client Type Over Time')
ax.axhline(y=0, color='black', linewidth=0.5)
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'flow_analytics.png'), dpi=150, bbox_inches='tight')
plt.show()
print(f"  Saved: flow_analytics.png")

# ============================================================
# 8. VISUALIZATIONS — PAGE 2: PRICING ANALYSIS
# ============================================================

fig2, axes2 = plt.subplots(3, 2, figsize=(18, 20))
fig2.suptitle(
    'FX Client-Adaptive Pricing Engine — Pricing Analysis\n'
    'Yashodhan Sharma',
    fontsize=16, fontweight='bold', y=1.02
)

# --- Plot 1: Spread Breakdown — Safe vs Toxic ---
ax = axes2[0, 0]
categories = ['Base\nSpread', 'Toxicity\nAdjust', 'Volatility\nAdjust', 'Size\nAdjust', 'Time\nAdjust']
safe_values = [0.8, 0.0, 0.3, 0.2, 0.0]
toxic_values = [0.8, 2.5, 0.3, 0.2, 0.0]

x = np.arange(len(categories))
width = 0.35

ax.bar(x - width/2, safe_values, width, label='BMW Treasury (Safe)',
       color='#2ecc71', edgecolor='black', alpha=0.8)
ax.bar(x + width/2, toxic_values, width, label='Citadel (Toxic)',
       color='#e74c3c', edgecolor='black', alpha=0.8)
ax.set_ylabel('Pips')
ax.set_title('Spread Breakdown: Safe vs Toxic Client')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=8)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
ax.annotate(f'Total: {sum(safe_values):.1f} pips', xy=(4, sum(safe_values) + 0.1),
            fontsize=9, fontweight='bold', color='#2ecc71', ha='center')
ax.annotate(f'Total: {sum(toxic_values):.1f} pips', xy=(4, sum(toxic_values) + 0.1),
            fontsize=9, fontweight='bold', color='#e74c3c', ha='center')

# --- Plot 2: Recommended Spread by Client ---
ax = axes2[0, 1]
client_spreads = []
for _, row in toxicity.iterrows():
    score = row['toxicity_score']
    base = 0.8
    if score >= 80:
        tox_adj = 2.5
    elif score >= 60:
        tox_adj = 1.5
    elif score >= 40:
        tox_adj = 0.8
    elif score >= 20:
        tox_adj = 0.3
    else:
        tox_adj = 0.0
    total = base + tox_adj + 0.3 + 0.2
    client_spreads.append({
        'client_id': row['client_id'],
        'client_type': row['client_type'],
        'recommended_spread': total
    })

spread_df = pd.DataFrame(client_spreads).sort_values('recommended_spread', ascending=True)
bar_colors = [colors_map.get(t, 'gray') for t in spread_df['client_type']]
ax.barh(range(len(spread_df)), spread_df['recommended_spread'].values,
        color=bar_colors, edgecolor='black', alpha=0.8)
ax.set_yticks(range(len(spread_df)))
ax.set_yticklabels(spread_df['client_id'].values, fontsize=7)
ax.set_xlabel('Recommended Spread (pips)')
ax.set_title('Recommended Spread by Client\n(10M EURUSD, Normal Vol, London Hours)')
ax.grid(True, alpha=0.3, axis='x')

# --- Plot 3: Inventory Skew Visualization ---
ax = axes2[1, 0]
inventories = np.arange(-40, 45, 5)
skews = []
for inv in inventories:
    utilization = abs(inv) / 50
    skew_intensity = 0.1 + 0.4 * utilization
    if inv > 0:
        skew = -skew_intensity
    elif inv < 0:
        skew = +skew_intensity
    else:
        skew = 0
    skews.append(skew)

colors_skew = ['green' if s <= 0 else 'red' for s in skews]
ax.bar(inventories, skews, width=4, color=colors_skew, edgecolor='black', alpha=0.7)
ax.set_xlabel('Current Inventory (Millions)')
ax.set_ylabel('Price Skew (pips)')
ax.set_title('Inventory Skew: How Position Shifts Our Quote')
ax.axhline(y=0, color='black', linewidth=0.5)
ax.axvline(x=0, color='black', linewidth=0.5)
ax.grid(True, alpha=0.3)
ax.annotate('We are SHORT\nRaise bid to attract\nsellers (reduce short)',
            xy=(-30, 0.3), fontsize=7, ha='center',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
ax.annotate('We are LONG\nLower ask to attract\nbuyers (reduce long)',
            xy=(30, -0.3), fontsize=7, ha='center',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

# --- Plot 4: Volatility Regime Impact ---
ax = axes2[1, 1]
vol_regimes_labels = ['Low\n(<5%)', 'Normal\n(5-10%)', 'Elevated\n(10-15%)', 'High\n(15-25%)', 'Crisis\n(>25%)']
vol_adjustments = [0.0, 0.3, 0.8, 1.5, 3.0]
base_spread = 0.8
total_spreads = [base_spread + adj for adj in vol_adjustments]
colors_vol = ['#2ecc71', '#3498db', '#f39c12', '#e67e22', '#e74c3c']

bars = ax.bar(vol_regimes_labels, total_spreads, color=colors_vol, edgecolor='black', alpha=0.8)
ax.set_ylabel('Total Spread (pips)')
ax.set_title('Spread Widening by Volatility Regime')
ax.grid(True, alpha=0.3, axis='y')
for bar, adj in zip(bars, vol_adjustments):
    if adj > 0:
        ax.annotate(f'+{adj}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

# --- Plot 5: Win Rate vs Toxicity ---
ax = axes2[2, 0]
for client_type, color in colors_map.items():
    mask = toxicity['client_type'] == client_type
    if mask.any():
        ax.scatter(
            toxicity[mask]['toxicity_score'],
            toxicity[mask]['win_rate'] * 100,
            c=color, label=client_type, s=120, edgecolors='black', alpha=0.8, zorder=3
        )
z = np.polyfit(toxicity['toxicity_score'], toxicity['win_rate'] * 100, 1)
p = np.poly1d(z)
x_line = np.linspace(0, 100, 100)
ax.plot(x_line, p(x_line), 'k--', alpha=0.4, linewidth=1, label='Trend')
ax.set_xlabel('Toxicity Score')
ax.set_ylabel('Our Win Rate (%)')
ax.set_title('Win Rate vs Client Toxicity')
ax.legend(fontsize=7)
ax.axhline(y=50, color='gray', linestyle=':', alpha=0.5)
ax.grid(True, alpha=0.3)

# --- Plot 6: Revenue Heatmap ---
ax = axes2[2, 1]
pivot = trades.pivot_table(
    values='our_pnl_5min',
    index='client_id',
    columns='pair',
    aggfunc='mean'
).round(2)
pivot['total'] = pivot.mean(axis=1)
pivot = pivot.sort_values('total', ascending=False)
pivot = pivot.drop(columns='total')

im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto', vmin=-3, vmax=3)
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels(pivot.columns, fontsize=8)
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels(pivot.index, fontsize=6)
ax.set_title('Average P&L Heatmap: Client x Pair\n(Green = profitable, Red = losing)')
plt.colorbar(im, ax=ax, label='Avg P&L (pips)', shrink=0.8)
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        val = pivot.values[i, j]
        if not np.isnan(val):
            ax.text(j, i, f'{val:.1f}', ha='center', va='center', fontsize=5,
                    color='white' if abs(val) > 1.5 else 'black')

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'pricing_analysis.png'), dpi=150, bbox_inches='tight')
plt.show()
print(f"  Saved: pricing_analysis.png")

# ============================================================
# 9. VISUALIZATIONS — PAGE 3: QUOTE COMPARISON CARDS
# ============================================================

fig3, axes3 = plt.subplots(1, 2, figsize=(18, 10))
fig3.suptitle(
    'FX Quote Comparison: Same Trade, Different Clients\n'
    '10M EURUSD BUY | London Hours | Normal Volatility',
    fontsize=14, fontweight='bold', y=1.02
)


def draw_quote_card(ax, client_name, client_type, toxicity_score,
                    bid, ask, spread, skew, base, tox_adj, vol_adj,
                    size_adj, time_adj, win_rate, avg_pnl, color):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    ax.add_patch(plt.Rectangle((0.5, 0.5), 9, 9, fill=True,
                                facecolor=color, alpha=0.1, edgecolor=color, linewidth=3))

    ax.text(5, 9, client_name, fontsize=18, fontweight='bold', ha='center', va='center')
    ax.text(5, 8.4, f'{client_type} | Toxicity: {toxicity_score}/100',
            fontsize=11, ha='center', va='center', color='gray')

    ax.add_patch(plt.Rectangle((1.5, 5.8), 7, 2.2, fill=True,
                                facecolor='white', edgecolor='black', linewidth=2))
    ax.text(5, 7.5, f'BID: {bid}', fontsize=14, fontweight='bold',
            ha='center', va='center', family='monospace')
    ax.text(5, 6.8, f'ASK: {ask}', fontsize=14, fontweight='bold',
            ha='center', va='center', family='monospace')
    ax.text(5, 6.1, f'SPREAD: {spread} pips | SKEW: {skew} pips',
            fontsize=10, ha='center', va='center', family='monospace')

    ax.text(1.5, 5.2, 'Spread Breakdown:', fontsize=10, fontweight='bold')
    ax.text(1.5, 4.7, f'  Base:       {base} pips', fontsize=9, family='monospace')
    ax.text(1.5, 4.3, f'  Toxicity:  +{tox_adj} pips', fontsize=9, family='monospace',
            color='red' if tox_adj > 0 else 'black')
    ax.text(1.5, 3.9, f'  Volatility:+{vol_adj} pips', fontsize=9, family='monospace')
    ax.text(1.5, 3.5, f'  Size:      +{size_adj} pips', fontsize=9, family='monospace')
    ax.text(1.5, 3.1, f'  Time:      +{time_adj} pips', fontsize=9, family='monospace')

    ax.text(1.5, 2.3, 'Historical Performance:', fontsize=10, fontweight='bold')
    ax.text(1.5, 1.8, f'  Our win rate:  {win_rate}%', fontsize=9, family='monospace')
    ax.text(1.5, 1.4, f'  Avg P&L:       {avg_pnl} pips/trade', fontsize=9, family='monospace',
            color='green' if float(avg_pnl) > 0 else 'red')


bmw_data = toxicity[toxicity['client_id'] == 'BMW_Treasury'].iloc[0]
cit_data = toxicity[toxicity['client_id'] == 'Citadel'].iloc[0]

draw_quote_card(
    axes3[0],
    client_name='BMW Treasury',
    client_type='Corporate',
    toxicity_score=bmw_data['toxicity_score'],
    bid='1.08443',
    ask='1.08458',
    spread='1.5',
    skew='-0.2',
    base=0.8, tox_adj=0.0, vol_adj=0.3, size_adj=0.2, time_adj=0.0,
    win_rate=f"{bmw_data['win_rate']*100:.0f}",
    avg_pnl=f"{bmw_data['avg_pnl_5min']:.2f}",
    color='green'
)

draw_quote_card(
    axes3[1],
    client_name='Citadel Securities',
    client_type='Hedge Fund',
    toxicity_score=cit_data['toxicity_score'],
    bid='1.08425',
    ask='1.08482',
    spread='5.7',
    skew='-0.2',
    base=0.8, tox_adj=2.5, vol_adj=0.3, size_adj=0.2, time_adj=0.0,
    win_rate=f"{cit_data['win_rate']*100:.0f}",
    avg_pnl=f"{cit_data['avg_pnl_5min']:.2f}",
    color='red'
)

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'quote_comparison.png'), dpi=150, bbox_inches='tight')
plt.show()
print(f"  Saved: quote_comparison.png")

# ============================================================
# 10. FINAL SUMMARY
# ============================================================

profitable_clients = (spread_analysis['avg_pnl'] > 0).sum()
losing_clients = (spread_analysis['avg_pnl'] <= 0).sum()
hf_avg_move = toxicity[toxicity['client_type'] == 'Hedge Fund']['avg_move_5min'].mean()

print(f"\n\n{'='*60}")
print(f"  EXECUTIVE SUMMARY")
print(f"{'='*60}")
print(f"""
  BOOK OVERVIEW:
    Total trades analyzed:     {len(trades)}
    Total clients:             {len(toxicity)}
    Profitable clients:        {profitable_clients}
    Losing clients:            {losing_clients}
    Total P&L:                 {total_pnl:.0f} pips

  KEY FINDINGS:
    1. Hedge fund flow is consistently toxic — average {hf_avg_move:.1f} pips
       adverse selection within 5 minutes

    2. Corporate and sovereign flow is highly profitable —
       predictable, non-informed, tight spreads still generate positive P&L

    3. Asset manager flow is mixed — some informed (directional),
       some passive (rebalancing)

  RECOMMENDATIONS:
    1. WIDEN spreads to toxic hedge funds by 1.5-2.5 pips
    2. TIGHTEN spreads to corporates to win more flow
    3. MONITOR asset managers individually — toxicity varies
    4. INCREASE spreads during Asia session
    5. IMPLEMENT inventory skew to reduce position risk
""")

print(f"{'='*60}")
print(f"  PROJECT COMPLETE")
print(f"{'='*60}")
print(f"""
  Files generated:
    trade_history.csv      — {len(trades)} simulated FX trades
    client_profiles.csv    — Client definitions
    toxicity_profiles.csv  — Client toxicity analysis
    flow_analytics.png     — 6-panel flow analytics dashboard
    pricing_analysis.png   — 6-panel pricing engine analysis
    quote_comparison.png   — Side-by-side quote cards

  Built with: Python, NumPy, Pandas, Matplotlib
""")