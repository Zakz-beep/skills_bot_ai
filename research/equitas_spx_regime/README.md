# Riset Equitas (`SPX + VIX + US10Y + Makro AS`): Benchmark 13 Model Regim, Audit RL & Sistem Terpadu `SURE` (`2022–2026`)

> **Cakupan Data & Provenans:** Studi ini memakai data lokal `Data_market/Equitas/` (`SPX 30m`, `VIX 30m`, `US10Y` harian, serta rilis makro bulanan AS `Core CPI`, `Core PCE`, `Fed Rate`, `NFP` dengan *publication lag* konservatif). Seluruh parameter model dioptimasi secara ketat pada **Inner Train (`2022–2023`) -> Inner Validation (`2024`)**, di-*refit* di akhir `2024`, dan diuji **Out-of-Sample (`2025-01-01` s.d. `2026-12-03`, `N = 482` hari)**, kemudian diverifikasi ulang lewat **Expanding Walk-Forward (`2022-08-11` – `2026-12-03`, `N = 1.081` hari)**.

![Leaderboard 1 & Stabilitas Episode](charts/equitas_regime_leaderboard_and_opt.png)

---

## 1. Benchmark 13 Model Across 7 Keluarga (Strict OOS `2025–2026`, `N = 482` Hari)

1. **Leaderboard 1 — *Regime & Risk Forecasting* (`0–100`):**
   - **#1 `HAR-RV + VIX`** (**`85.3`** | OOS Vol $R^2 = \mathbf{0.439}$, QLIKE $= \mathbf{0.4143}$, Tail ROC-AUC $= 0.785$)
   - **#2 `HAR-RV (Corsi 2009)`** (**`80.4`** | $R^2 = 0.406$, QLIKE $= 0.4327$)
   - **#3 `Optimal HMM (K=3, diag, EMA5, spx_only)`** (**`79.3`** | **#1 Tail-Shock Classifier `ROC-AUC = 0.805`**, $R^2 = 0.176$)
   - **#4–6 Supervised ML:** `Ridge + Logit` (`73.8`) mengungguli `MLP` (`69.1`) dan `HistGBM` (`59.6`).
   - **#7 `BOCPD / OCPD (Student-t, lam=20, kap=1.0, alp=2.0)`** (`59.2` | $R^2 = 0.319$ tertinggi di kelas model regim).
   - **#8 `Optimal HSMM (K=4, poisson_long, EMA3)`** (`55.8` | paling stabil: *switch* `6.2%/hari`, durasi median `12.0` hari).
   - **Catatan Data VIX:** `VIX_indices_30m` lokal baru tersedia sejak `2023-02-14` (`0` baris di `2022`), sehingga `HMM (+VIX/VRP)` gagal berlatih pada *bear market* 2022 (`0.00` OOS Sharpe).

2. **Leaderboard 2 — *Economic Capital Allocation* (Net `2 bps`, `2025–2026`):**
   - **#1 `RL: Tabular Q-Learning` (`gamma=0.5, risk_lambda=2.0`):** **`85.3`** | **`+21.72%`**, **Sharpe `1.07`**, **Max DD `-11.36%`**, **Calmar `0.95`**, namun *turnover* tinggi **`73.56x/thn`**.
   - **#2 `BOCPD / OCPD (Student-t)`:** **`71.8`** | **`+25.56%`**, **Sharpe `0.85`**, Max DD `-15.80%`, *turnover* rendah **`19.17x/thn`** (mengalahkan `SPX Buy & Hold +24.34%` / Sh `0.75` / DD `-18.90%`).
   - **#10 `RL: Recurrent RL`:** Overfit berat (`Val Sharpe 2.02 -> OOS Sharpe 0.35`, Max DD `-23.09%`).

![Ekuitas & Alokasi OOS 2025-2026](charts/equitas_rl_vs_regime_allocations_2025_2026.png)

---

## 2. Audit `RL: Tabular Q-Learning` & Bahaya Biaya Transaksi

![Audit Q-Learning 12-State & Stress Test Biaya](charts/equitas_rl_qlearning_2026.png)

- **Bukan kebetulan *seed*:** `seed=42` (`Full OOS Sharpe 1.07`) justru paling konservatif dibanding 10 *seed* acak `0..9` (`median Sharpe 1.44`, rentang `1.16–1.66`).
- **Mesin *Policy* 12-State:** Agen belajar menjadi `0%` *cash* saat `RateSurge` (`us10y_chg_20d > +25 bp`) dan saat reli rendah volatilitas jenuh (`S02: LowVol | Trend+ | RateCalm`), serta memotong 3 *drawdown* terbesar 2026 secara ekstrem (Okt–Nov Shock: SPX `-11.62%` vs Raw RL `-1.08%`).
- **Titik *Breakeven* Biaya:** Alpha Q-Learning murni bertahan hingga **`5.67 bps`** (vs `BOCPD`) dan **`6.39 bps`** (vs `SPX B&H`). Di `10 bps`, Sharpe Q-Learning jatuh dari `1.07 -> 0.49`.

---

## 3. Arsitektur Terpadu: **`SPX Unified Regime Engine (SURE)`**

![Dashboard SURE 2026](charts/spx_unified_regime_system_2026.png)

Memisahkan tiga modul agar bebas *double-deleveraging* (`0.70 * BOCPD + 0.30 * RL_5Seed`):
1. **Modul 1 (`R0..R4` Label Prioritas):** `R4: CRISIS_STRESS` (`hmm==2`) -> `R3: RATE_SHOCK` (`us10y_chg_20d > +0.25`) -> `R2: BREAK_WATCH` (`bocpd_cp5d > 0.30`, `UP`/`COOLING`) -> `R1: TRANSITIONAL` (`hmm==1`) -> `R0: CALM_EXPANSION`.
2. **Modul 2 (Volatility & Break Gauge):** `HAR-RV + VIX` & `BOCPD cp5d`.
3. **Modul 3 (`SURE-CoreSat-70/30`):** Memangkas *turnover* Q-Learning lebih dari separuh sambil menjaga Sharpe tinggi dan *drawdown* rendah.

### Hasil *Expanding Walk-Forward* Penuh **`2022–2026`** (`2022-08-11` – `2026-12-03`, `N = 1.081` Hari)

![Walk-Forward 2022-2026](charts/equitas_sure_walkforward_2022_2026.png)

| Strategi (`N = 1.081`, Net `2 bps`) | Return | CAGR | Sharpe | Max DD | Calmar | `10 bps` (Ret / Sharpe) | Turnover |
|---|---:|---:|---:|---:|---:|---|---:|
| **RL Q-Learning (5-Seed WF)** | +61.43% | 11.81% | **1.26** | **-8.42%** | **1.40** | +19.86% / 0.50 | `86.79x` |
| **`SURE-CoreSat-50/50 (5-Seed WF)`** | +69.13% | 13.03% | **1.15** | -12.14% | 1.07 | +43.19% / 0.80 | `48.56x` |
| **`SURE-CoreSat-70/30 (5-Seed WF)`** | **+71.24%** | **13.36%** | **1.04** | **-13.75%** | **0.97** | **+51.93%** / **0.82** | **`34.90x`** |
| **BOCPD / OCPD (Expanding WF)** | **+73.31%** | **13.68%** | 0.89 | -16.49% | 0.83 | **+63.97%** / 0.81 | **`16.14x`** |
| **SPX Buy & Hold (1.0x)** | +73.28% | 13.67% | 0.87 | -18.90% | 0.72 | +73.28% / 0.87 | `0.00x` |

---

## 4. Audit Forensik (Overfitting, Keberuntungan & Lookahead)

![Forensic Audit](charts/equitas_sure_overfit_luck_audit.png)

- **Zero Pipeline Lookahead:** `Purged Refit` (`-1` hari batas) justru mencatat Sharpe **`1.07`**; dengan **`1-Day Execution Delay (t+2)`**, `SURE-70/30` tetap di Sharpe **`0.92`** (`+58.76%`, DD `-15.09%`), sementara `RL 5-Seed` tunggal turun `1.26 -> 0.70` dan `BOCPD` tidak berubah (`0.89 -> 0.89`).
- **Bukan Overfitting:** **`13/13` perturbasi tetangga** mengalahkan `SPX B&H` di Sharpe (`0.98–1.12`) & Max DD (`-11.44%` s.d. `-16.64%`), dan seluruh `11` titik *blend* `0–100%` mengalahkan Sharpe `SPX` (`0.87`).
- **Signifikansi Statistik:** *Timing* (`2.000` *block-permutation* `p = 0.0250`) dan pemangkasan *Max DD* (`5.000` *block-bootstrap* `p = 0.0442`) lolos uji klasik `< 5%`, namun keunggulan `ΔSharpe` (`+0.17` di sampel `4,3` tahun) masih di wilayah *borderline* (`p ≈ 0.10`) dan bergantung pada biaya eksekusi rendah (`<= 5 bps`).

---

## Pemakaian CLI Hermes (`tools/spx_regime_cli.py`)

```bash
# Status live (^GSPC, ^VIX, ^TNX)
python tools/spx_regime_cli.py regime --source live --range 5y --format compact

# Evaluasi data lokal 30m Equitas
python tools/spx_regime_cli.py regime --source local --format compact
python tools/spx_regime_cli.py backtest --source local --tc-bps 2.0 --format compact
python tools/spx_regime_cli.py policy --source local --format compact
```

File JSON terstruktur lengkap tersimpan di [`results/`](results/):
- [`results/equitas_benchmark_results.json`](results/equitas_benchmark_results.json)
- [`results/equitas_rl_qlearning_lab.json`](results/equitas_rl_qlearning_lab.json)
- [`results/spx_unified_regime_results.json`](results/spx_unified_regime_results.json)
- [`results/sure_walkforward_2022_2026.json`](results/sure_walkforward_2022_2026.json)
- [`results/sure_overfit_luck_audit.json`](results/sure_overfit_luck_audit.json)
