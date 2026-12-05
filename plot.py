#!/usr/bin/env python3
"""
AI-Assisted Pedal Interpretation System — Visualization
Generates all comparison graphs from C++ simulation telemetry.
"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict

DATA_DIR  = os.path.dirname(__file__) + "/data"
PLOT_DIR  = os.path.dirname(__file__) + "/plots"
os.makedirs(PLOT_DIR, exist_ok=True)

COLORS = {
    'raw':     '#e74c3c',
    'ai':      '#3498db',
    'final':   '#2ecc71',
    'speed':   '#9b59b6',
    'bg':      '#0f0f1a',
    'grid':    '#2a2a3e',
    'text':    '#ecf0f1',
    'accent':  '#f39c12',
}

def load_csv(path):
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({k: v for k, v in r.items()})
    return rows

def to_float(rows, key):
    return [float(r[key]) for r in rows]

def group_by_scenario(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['scenario']].append(r)
    return groups

def style_ax(ax, title, xlabel, ylabel):
    ax.set_facecolor(COLORS['bg'])
    ax.set_title(title, color=COLORS['text'], fontsize=10, fontweight='bold', pad=8)
    ax.set_xlabel(xlabel, color=COLORS['text'], fontsize=8)
    ax.set_ylabel(ylabel, color=COLORS['text'], fontsize=8)
    ax.tick_params(colors=COLORS['text'], labelsize=7)
    ax.grid(True, color=COLORS['grid'], linewidth=0.5, alpha=0.8)
    ax.spines['bottom'].set_color(COLORS['grid'])
    ax.spines['top'].set_color(COLORS['grid'])
    ax.spines['left'].set_color(COLORS['grid'])
    ax.spines['right'].set_color(COLORS['grid'])
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(COLORS['text'])
    leg = ax.get_legend()
    if leg:
        leg.get_frame().set_facecolor('#1a1a2e')
        leg.get_frame().set_edgecolor(COLORS['grid'])
        for t in leg.get_texts():
            t.set_color(COLORS['text'])

# ─── Plot 1: Before vs After Smoothing (Jerky Driver) ────────────────────────
def plot_smoothing_comparison(groups):
    key = "Jerky Driver [NORMAL]"
    if key not in groups:
        print(f"  [skip] {key} not found"); return
    rows = groups[key]
    t   = to_float(rows, 'time')
    raw = to_float(rows, 'raw_pedal')
    ai  = to_float(rows, 'ai_smoothed')
    fin = to_float(rows, 'final_output')
    spd = to_float(rows, 'speed')

    fig, axes = plt.subplots(3, 1, figsize=(14, 9))
    fig.patch.set_facecolor(COLORS['bg'])
    fig.suptitle('Before vs After AI Smoothing — Jerky Driver',
                 color=COLORS['text'], fontsize=13, fontweight='bold', y=0.98)

    axes[0].plot(t, raw, color=COLORS['raw'],   lw=1.2, alpha=0.9, label='Raw Pedal Output')
    axes[0].plot(t, ai,  color=COLORS['ai'],    lw=1.5, alpha=0.9, label='AI Smoothed (ODE+Residual)')
    axes[0].plot(t, fin, color=COLORS['final'], lw=1.8, alpha=0.9, label='Final Safe Output')
    style_ax(axes[0], 'Acceleration Output Comparison (m/s²)', '', 'Acceleration (m/s²)')

    # Difference / correction signal
    correction = [a - r for a, r in zip(ai, raw)]
    axes[1].fill_between(t, correction, 0, alpha=0.5, color=COLORS['accent'])
    axes[1].plot(t, correction, color=COLORS['accent'], lw=1.0, label='AI Correction (ODE residual)')
    axes[1].axhline(0, color=COLORS['text'], lw=0.5, alpha=0.4)
    style_ax(axes[1], 'AI Correction Signal', '', 'Correction (m/s²)')

    axes[2].plot(t, spd, color=COLORS['speed'], lw=1.5, label='Vehicle Speed')
    style_ax(axes[2], 'Vehicle Speed', 'Time (s)', 'Speed (m/s)')

    for ax in axes:
        ax.legend(fontsize=8, loc='upper right')
    plt.tight_layout()
    out = f"{PLOT_DIR}/01_smoothing_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
    plt.close()
    print(f"  [✓] {out}")

# ─── Plot 2: Mode Switching Demo ─────────────────────────────────────────────
def plot_mode_switching(groups):
    modes = [
        ("Jerky Driver [NORMAL]", "NORMAL — Full AI"),
        ("Jerky Driver [SPORT]",  "SPORT — Reduced AI"),
        ("Jerky Driver [RAW]",    "RAW — AI Off"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=False)
    fig.patch.set_facecolor(COLORS['bg'])
    fig.suptitle('Drive Mode Switching Demo — Same Jerky Driver Input',
                 color=COLORS['text'], fontsize=13, fontweight='bold')

    colors_mode = [COLORS['final'], COLORS['ai'], COLORS['raw']]
    for i, (key, label) in enumerate(modes):
        if key not in groups: continue
        rows = groups[key]
        t   = to_float(rows, 'time')
        raw = to_float(rows, 'raw_pedal')
        fin = to_float(rows, 'final_output')
        axes[i].plot(t, raw, color=COLORS['raw'],   lw=1.0, alpha=0.5, label='Raw')
        axes[i].plot(t, fin, color=colors_mode[i],  lw=1.8, label=label)
        style_ax(axes[i], label, 'Time (s)' if i==2 else '', 'Accel (m/s²)')
        axes[i].legend(fontsize=8)

    plt.tight_layout()
    out = f"{PLOT_DIR}/02_mode_switching.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
    plt.close()
    print(f"  [✓] {out}")

# ─── Plot 3: Multi-scenario Overview ─────────────────────────────────────────
def plot_multi_scenario(groups):
    scenarios = [
        "Smooth Driver [NORMAL]",
        "Jerky Driver [NORMAL]",
        "Stop-and-Go City [NORMAL]",
        "Highway Cruise [NORMAL]",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.patch.set_facecolor(COLORS['bg'])
    fig.suptitle('All Driving Scenarios — AI Smoothing Performance',
                 color=COLORS['text'], fontsize=13, fontweight='bold')
    axes_flat = axes.flatten()

    for i, key in enumerate(scenarios):
        if key not in groups: continue
        rows = groups[key]
        t   = to_float(rows, 'time')
        raw = to_float(rows, 'raw_pedal')
        fin = to_float(rows, 'final_output')
        spd = to_float(rows, 'speed')

        ax  = axes_flat[i]
        ax2 = ax.twinx()

        ax.plot(t, raw, color=COLORS['raw'],   lw=1.0, alpha=0.6, label='Raw')
        ax.plot(t, fin, color=COLORS['final'], lw=1.5, label='Smoothed')
        ax2.plot(t, spd, color=COLORS['speed'], lw=1.0, alpha=0.4, linestyle='--')
        ax2.set_ylabel('Speed (m/s)', color=COLORS['speed'], fontsize=7)
        ax2.tick_params(colors=COLORS['speed'], labelsize=7)
        ax2.set_facecolor(COLORS['bg'])

        style_ax(ax, key.replace(' [NORMAL]',''), 'Time (s)', 'Accel (m/s²)')
        ax.legend(fontsize=7)

    plt.tight_layout()
    out = f"{PLOT_DIR}/03_all_scenarios.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
    plt.close()
    print(f"  [✓] {out}")

# ─── Plot 4: Variance / Smoothness Bar Chart ──────────────────────────────────
def plot_metrics_bars(groups):
    labels, var_raw, var_smooth, gains = [], [], [], []

    order = [
        "Smooth Driver [NORMAL]",
        "Jerky Driver [NORMAL]",
        "Jerky Driver [SPORT]",
        "Stop-and-Go City [NORMAL]",
        "Highway Cruise [NORMAL]",
    ]
    for key in order:
        if key not in groups: continue
        rows = groups[key]
        raw  = np.array(to_float(rows, 'raw_pedal'))
        fin  = np.array(to_float(rows, 'final_output'))
        vr   = float(np.var(raw))
        vs   = float(np.var(fin))
        gain = 100.0 * (1.0 - vs / max(vr, 1e-9))
        labels.append(key.replace(' [NORMAL]','').replace(' [SPORT]',' [S]'))
        var_raw.append(vr)
        var_smooth.append(vs)
        gains.append(gain)

    x   = np.arange(len(labels))
    w   = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor(COLORS['bg'])
    fig.suptitle('Smoothness Metrics: Variance Reduction & Gain',
                 color=COLORS['text'], fontsize=13, fontweight='bold')

    bars1 = ax1.bar(x - w/2, var_raw,    w, label='Raw Variance',      color=COLORS['raw'],   alpha=0.85)
    bars2 = ax1.bar(x + w/2, var_smooth, w, label='Smoothed Variance',  color=COLORS['final'], alpha=0.85)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=20, ha='right', fontsize=8)
    style_ax(ax1, 'Output Variance by Scenario', 'Scenario', 'Variance (m/s²)²')
    ax1.legend(fontsize=8)

    bar_c = [COLORS['final'] if g > 0 else COLORS['raw'] for g in gains]
    ax2.bar(x, gains, color=bar_c, alpha=0.85)
    for xi, g in zip(x, gains):
        ax2.text(xi, g + 0.5, f"{g:.1f}%", ha='center', color=COLORS['text'], fontsize=8)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=20, ha='right', fontsize=8)
    ax2.axhline(0, color=COLORS['text'], lw=0.5)
    style_ax(ax2, 'Smoothness Gain % (higher = better)', 'Scenario', 'Gain (%)')

    plt.tight_layout()
    out = f"{PLOT_DIR}/04_metrics_bars.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
    plt.close()
    print(f"  [✓] {out}")

# ─── Plot 5: Cybersecurity / Fail-safe ───────────────────────────────────────
def plot_attack_demo():
    path = f"{DATA_DIR}/attack_telemetry.csv"
    if not os.path.exists(path):
        print("  [skip] attack_telemetry.csv not found"); return
    rows   = load_csv(path)
    t      = to_float(rows, 'time')
    raw    = to_float(rows, 'raw_pedal')
    fin    = to_float(rows, 'final_output')
    ai_act = [float(r['ai_active']) for r in rows]
    clamped= [float(r['clamped'])   for r in rows]

    fig, axes = plt.subplots(3, 1, figsize=(14, 9))
    fig.patch.set_facecolor(COLORS['bg'])
    fig.suptitle('🔐 Cybersecurity Demo — Sensor Attack & Fail-safe Response',
                 color=COLORS['text'], fontsize=13, fontweight='bold')

    # Highlight attack frames (invalid sensor values → raw > 1.0 or < 0)
    attack_mask = [abs(r) > 4.5 for r in raw]
    axes[0].plot(t, raw, color=COLORS['raw'],   lw=1.0, label='Raw (attacked) pedal signal')
    axes[0].plot(t, fin, color=COLORS['final'], lw=1.5, label='System Output (after safety)')
    for i, (ti, atk) in enumerate(zip(t, attack_mask)):
        if atk:
            axes[0].axvline(ti, color=COLORS['accent'], alpha=0.15, lw=1.0)
    style_ax(axes[0], 'System Output Under Sensor Attack', '', 'Accel (m/s²)')
    axes[0].legend(fontsize=8)

    axes[1].fill_between(t, ai_act, step='pre', alpha=0.7,
                         color=COLORS['ai'], label='AI Active')
    fallback = [1.0 - a for a in ai_act]
    axes[1].fill_between(t, fallback, step='pre', alpha=0.7,
                         color=COLORS['raw'], label='Fallback (Deterministic)')
    style_ax(axes[1], 'AI Active vs Deterministic Fallback', '', 'State')
    axes[1].legend(fontsize=8)
    axes[1].set_yticks([0, 1]); axes[1].set_yticklabels(['Fallback', 'AI ON'])

    axes[2].fill_between(t, clamped, step='pre', alpha=0.8,
                         color=COLORS['accent'], label='Safety Clamp Triggered')
    style_ax(axes[2], 'Safety Clamp Events', 'Time (s)', 'Clamped')
    axes[2].legend(fontsize=8)
    axes[2].set_yticks([0, 1]); axes[2].set_yticklabels(['No', 'Yes'])

    plt.tight_layout()
    out = f"{PLOT_DIR}/05_attack_failsafe.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
    plt.close()
    print(f"  [✓] {out}")

# ─── Plot 6: Full Architecture Summary Dashboard ──────────────────────────────
def plot_architecture_dashboard(groups):
    key = "Jerky Driver [NORMAL]"
    if key not in groups: return
    rows = groups[key]
    t    = to_float(rows, 'time')[:400]
    raw  = to_float(rows, 'raw_pedal')[:400]
    ai   = to_float(rows, 'ai_smoothed')[:400]
    fin  = to_float(rows, 'final_output')[:400]
    spd  = to_float(rows, 'speed')[:400]
    t    = t[:len(raw)]

    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor(COLORS['bg'])
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # Main signal comparison (large)
    ax_main = fig.add_subplot(gs[0:2, 0:2])
    ax_main.plot(t, raw, color=COLORS['raw'],   lw=1.2, alpha=0.7, label='① Raw Pedal (noisy)')
    ax_main.plot(t, ai,  color=COLORS['ai'],    lw=1.5, alpha=0.9, label='② After Neural ODE')
    ax_main.plot(t, fin, color=COLORS['final'], lw=2.0,             label='③ Final (+ Safety Clamp)')
    style_ax(ax_main, 'Hybrid Control Pipeline — Signal Flow', 'Time (s)', 'Acceleration (m/s²)')
    ax_main.legend(fontsize=9, loc='upper right')

    # Speed subplot
    ax_spd = fig.add_subplot(gs[0:2, 2])
    ax_spd.plot(t, spd, color=COLORS['speed'], lw=1.5)
    ax_spd.fill_between(t, spd, alpha=0.2, color=COLORS['speed'])
    style_ax(ax_spd, 'Vehicle Speed', 'Time (s)', 'm/s')

    # PDF of outputs
    ax_hist = fig.add_subplot(gs[2, 0])
    ax_hist.hist(raw, bins=40, color=COLORS['raw'],   alpha=0.6, label='Raw', density=True)
    ax_hist.hist(fin, bins=40, color=COLORS['final'], alpha=0.6, label='Final', density=True)
    style_ax(ax_hist, 'Output Distribution', 'Accel (m/s²)', 'Density')
    ax_hist.legend(fontsize=7)

    # Rolling variance
    ax_var = fig.add_subplot(gs[2, 1])
    window = 20
    rv = [np.var(raw[max(0,i-window):i+1]) for i in range(len(raw))]
    fv = [np.var(fin[max(0,i-window):i+1]) for i in range(len(fin))]
    ax_var.plot(t, rv, color=COLORS['raw'],   lw=1.0, alpha=0.8, label='Raw variance')
    ax_var.plot(t, fv, color=COLORS['final'], lw=1.5, label='Final variance')
    style_ax(ax_var, 'Rolling Variance (window=20)', 'Time (s)', 'Variance')
    ax_var.legend(fontsize=7)

    # Text summary
    ax_txt = fig.add_subplot(gs[2, 2])
    ax_txt.set_facecolor('#1a1a2e')
    ax_txt.axis('off')
    vr = np.var(raw);  vs = np.var(fin)
    gain = 100.0*(1.0 - vs/max(vr,1e-9))
    summary = (
        f"  SYSTEM SUMMARY\n"
        f"  ─────────────────\n"
        f"  Architecture:\n"
        f"    Deterministic +\n"
        f"    Neural ODE +\n"
        f"    Residual Net\n\n"
        f"  Variance (raw) : {vr:.4f}\n"
        f"  Variance (out) : {vs:.4f}\n"
        f"  Smoothness gain: {gain:.1f}%\n\n"
        f"  Modes: NORMAL\n"
        f"         SPORT\n"
        f"         RAW\n\n"
        f"  Safety: ALWAYS ON"
    )
    ax_txt.text(0.05, 0.95, summary, transform=ax_txt.transAxes,
                fontsize=8.5, verticalalignment='top',
                color=COLORS['text'], fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='#0f0f1a', alpha=0.8))

    fig.suptitle('AI-Assisted Pedal Interpretation System — Architecture Dashboard',
                 color=COLORS['text'], fontsize=13, fontweight='bold', y=1.01)

    out = f"{PLOT_DIR}/06_dashboard.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
    plt.close()
    print(f"  [✓] {out}")


if __name__ == "__main__":
    print("Generating visualizations...")
    rows   = load_csv(f"{DATA_DIR}/telemetry.csv")
    groups = group_by_scenario(rows)
    print(f"  Loaded {len(rows)} records across {len(groups)} scenarios")

    plot_smoothing_comparison(groups)
    plot_mode_switching(groups)
    plot_multi_scenario(groups)
    plot_metrics_bars(groups)
    plot_attack_demo()
    plot_architecture_dashboard(groups)

    print(f"\n[✓] All plots saved to: {PLOT_DIR}/")
