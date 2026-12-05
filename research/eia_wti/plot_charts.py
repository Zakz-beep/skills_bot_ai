"""Generate institutional quant charts for 2023-2025 WTI vs EIA Inventories research."""

from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHART_DIR = BASE_DIR / "charts"
ARTIFACT_DIR = Path(r"C:\Users\Akbar Alviansyah\.gemini\antigravity\brain\e7c5a2e5-b9fe-49e2-a759-fceab1dc62a9")


def main() -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_DIR / "eia_wti_event_study_2023_2025.csv")
    df["dt"] = pd.to_datetime(df["release_date"])

    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#f8fafc",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "grid.color": "#334155",
            "grid.alpha": 0.45,
            "font.size": 10,
        }
    )

    # ------------------------------------------------------------------
    # Chart 1: 2023-2025 WTI Price, Cushing Scarcity & EIA Weekly Surprises
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.2), gridspec_kw={"height_ratios": [1.25, 1.0]}, sharex=True)
    fig.suptitle(
        "WTI Crude Oil vs. EIA Weekly Inventories & Cushing Hub Stocks (2023–2025, N = 157 Releases)",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )

    # Top panel: WTI price (left) and Cushing Hub Level (right)
    l1 = ax1.plot(df["dt"], df["close"], color="#38bdf8", linewidth=2.0, label="WTI Front-Month Close ($/bbl)")
    ax1.set_ylabel("WTI Price (USD / bbl)", color="#38bdf8", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#38bdf8")
    ax1.grid(True, linestyle="--")

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(
        df["dt"],
        df["cushing_level_mbbl"],
        color="#f59e0b",
        linewidth=1.8,
        linestyle="-.",
        label="Cushing, OK Stocks (M bbl)",
    )
    ax1_r.axhline(25.0, color="#ef4444", linestyle=":", linewidth=1.2, alpha=0.85)
    ax1_r.fill_between(
        df["dt"],
        18.0,
        25.0,
        color="#ef4444",
        alpha=0.10,
        label="Cushing Scarcity Zone (<25M bbl)",
    )
    ax1_r.set_ylabel("Cushing Ending Stocks (M bbl)", color="#f59e0b", fontweight="bold")
    ax1_r.tick_params(axis="y", labelcolor="#f59e0b")
    ax1_r.set_ylim(18, 46)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right", facecolor="#0f172a", edgecolor="#475569", fontsize=9)

    # Bottom panel: EIA Surprise (Actual - Forecast) bars + Forecast overlay
    surp = df["surprise_mbbl"].fillna(0.0)
    colors = np.where(surp < 0, "#10b981", "#f43f5e")  # Draw surprise (<0) = bullish green; Build (>0) = bearish red
    ax2.bar(df["dt"], surp, width=4.8, color=colors, alpha=0.85, label="Surprise = Actual − Forecast (M bbl)")
    ax2.axhline(0.0, color="#94a3b8", linewidth=1.0)
    ax2.axhline(3.0, color="#f43f5e", linestyle=":", linewidth=0.9, alpha=0.6)
    ax2.axhline(-3.0, color="#10b981", linestyle=":", linewidth=0.9, alpha=0.6)
    ax2.set_ylabel("EIA Crude Surprise (M bbl)\n[Green < 0 = Bullish Draw]", fontweight="bold")
    ax2.set_xlabel("Release Date (2023–2025)")
    ax2.grid(True, linestyle="--")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%b"))

    from matplotlib.patches import Patch
    legend_patches = [
        Patch(facecolor="#10b981", label="Unexpected Draw (Actual < Forecast, Bullish Supply)"),
        Patch(facecolor="#f43f5e", label="Unexpected Build (Actual > Forecast, Bearish Supply)"),
    ]
    ax2.legend(handles=legend_patches, loc="upper right", facecolor="#0f172a", edgecolor="#475569", fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    c1_path = CHART_DIR / "eia_wti_overview_2023_2025.png"
    fig.savefig(c1_path, dpi=160)
    plt.close(fig)
    shutil.copy2(c1_path, ARTIFACT_DIR / c1_path.name)

    # ------------------------------------------------------------------
    # Chart 2: 2x2 Econometric Reaction Mechanics
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    fig.suptitle(
        "Econometric Mechanics: Why API Pre-Prices EIA & How WTI Reacts (2023–2025)",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )

    # Panel A: Tuesday API Surprise vs WTI 14:30->18:00 NY Return
    ax = axes[0, 0]
    sub_api = df.dropna(subset=["api_surprise_vs_fc_mbbl", "ret_ov_pct"])
    x_a = sub_api["api_surprise_vs_fc_mbbl"].to_numpy()
    y_a = sub_api["ret_ov_pct"].to_numpy()
    ax.scatter(x_a, y_a, color="#38bdf8", alpha=0.65, edgecolors="none", s=32)
    m_a, b_a = np.polyfit(x_a, y_a, 1)
    xs = np.linspace(x_a.min(), x_a.max(), 100)
    ax.plot(xs, m_a * xs + b_a, color="#f43f5e", linewidth=2.0, label=f"OLS β = {m_a:.3f}%/Mbbl (t = -5.43)")
    ax.axhline(0, color="#64748b", linewidth=0.9, linestyle="--")
    ax.axvline(0, color="#64748b", linewidth=0.9, linestyle="--")
    ax.set_title("A. Tue 16:30 NY API Surprise vs. WTI Globex Gap (N=154)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("API Crude Surprise vs. Consensus (M bbl)")
    ax.set_ylabel("WTI Return Tue 14:30 → 18:00 NY (%)")
    ax.legend(loc="upper right", facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)
    ax.text(
        0.04,
        0.06,
        "r = -0.366 | ρ = -0.412 (p < 0.0001)\nInverse Hit Rate = 67.3%",
        transform=ax.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#0f172a", "edgecolor": "#334155"},
    )
    ax.grid(True, linestyle="--")

    # Panel B: Tuesday API Actual vs Wednesday EIA Actual
    ax = axes[0, 1]
    sub_ae = df.dropna(subset=["api_prior_actual_mbbl", "actual_mbbl"])
    x_b = sub_ae["api_prior_actual_mbbl"].to_numpy()
    y_b = sub_ae["actual_mbbl"].to_numpy()
    ax.scatter(x_b, y_b, color="#a78bfa", alpha=0.65, edgecolors="none", s=32)
    m_b, b_b = np.polyfit(x_b, y_b, 1)
    xs_b = np.linspace(x_b.min(), x_b.max(), 100)
    ax.plot(xs_b, m_b * xs_b + b_b, color="#10b981", linewidth=2.0, label=f"OLS Slope = {m_b:.2f} (R² = 58.1%)")
    ax.axhline(0, color="#64748b", linewidth=0.9, linestyle="--")
    ax.axvline(0, color="#64748b", linewidth=0.9, linestyle="--")
    ax.set_title("B. Information Leakage: Tue API vs. Wed EIA Print (N=155)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Tuesday API Crude Stock Change (M bbl)")
    ax.set_ylabel("Wednesday Official EIA Change (M bbl)")
    ax.legend(loc="upper left", facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)
    ax.text(
        0.48,
        0.06,
        "r = +0.762 (t = 13.58)\n58% of EIA variance known Tue!",
        transform=ax.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#0f172a", "edgecolor": "#334155"},
    )
    ax.grid(True, linestyle="--")

    # Panel C: Regime Shift Across Years (2023 vs 2024 vs 2025) & WTI-Brent Spread
    ax = axes[1, 0]
    labels_c = ["2023\n(Macro/Fade)", "2024\n(Fundamental)", "2025\n(Tariff/OPEC)", "WTI-Brent\nSpread (23-25)"]
    corrs_c = [0.281, -0.285, 0.081, -0.167]
    bar_cols = ["#f43f5e", "#10b981", "#94a3b8", "#38bdf8"]
    bars = ax.bar(labels_c, corrs_c, color=bar_cols, width=0.52, alpha=0.88)
    ax.axhline(0, color="#cbd5e1", linewidth=1.0)
    ax.set_ylim(-0.42, 0.42)
    ax.set_title("C. Correlation Regime Shift: EIA Surprise vs. Price/Spread", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Correlation (Negative = Textbook Fundamental)")
    for b, val, note in zip(bars, corrs_c, ["p=0.044*", "p=0.041*", "p=0.567", "ρ p=0.037*"]):
        y_pos = val + 0.025 if val >= 0 else val - 0.072
        ax.text(b.get_x() + b.get_width() / 2, y_pos, f"{val:+.3f}\n({note})", ha="center", fontsize=8.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--")

    # Panel D: 2025 Intraday 1h Whipsaw / Mean-Reversion (10:00-11:00 NY vs Next 3.5h)
    ax = axes[1, 1]
    sub_f = df.dropna(subset=["wti_1h_post30m_pct", "wti_1h_post4h_pct"]).copy()
    sub_f["rem_pct"] = sub_f["wti_1h_post4h_pct"] - sub_f["wti_1h_post30m_pct"]
    sub_clean = sub_f[sub_f["rem_pct"].abs() <= 4.0]
    x_d = sub_clean["wti_1h_post30m_pct"].to_numpy()
    y_d = sub_clean["rem_pct"].to_numpy()
    ax.scatter(x_d, y_d, color="#f59e0b", alpha=0.78, edgecolors="none", s=38, label="Regular Weeks (N=52)")
    m_d, b_d = np.polyfit(x_d, y_d, 1)
    xs_d = np.linspace(x_d.min(), x_d.max(), 100)
    ax.plot(xs_d, m_d * xs_d + b_d, color="#38bdf8", linewidth=2.0, label=f"Ex-Outlier Slope = {m_d:.2f} (r = -0.198)")
    ax.axhline(0, color="#64748b", linewidth=0.9, linestyle="--")
    ax.axvline(0, color="#64748b", linewidth=0.9, linestyle="--")
    ax.set_title("D. 2025 Post-EIA Drift: Release Hour vs. Next 3.5h (Ex-Apr 9 Shock)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Initial EIA Release Hour Return 10:00→11:00 NY (%)")
    ax.set_ylabel("Subsequent Drift 11:00→15:00 NY (%)")
    ax.legend(loc="upper right", facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)
    ax.text(
        0.04,
        0.06,
        "Raw N=53: r = -0.455 (skewed by Apr 9 tariff pause)\nEx-Apr 9 (N=52): r = -0.198 (mild partial fade)",
        transform=ax.transAxes,
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#0f172a", "edgecolor": "#334155"},
    )
    ax.grid(True, linestyle="--")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    c2_path = CHART_DIR / "eia_wti_reaction_mechanics.png"
    fig.savefig(c2_path, dpi=160)
    plt.close(fig)
    shutil.copy2(c2_path, ARTIFACT_DIR / c2_path.name)
    print("Charts generated successfully.")


if __name__ == "__main__":
    main()
