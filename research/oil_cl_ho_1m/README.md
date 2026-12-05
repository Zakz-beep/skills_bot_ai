# Riset Kuantitatif Futures Real-Volume `CL + HO` 1 Menit (`2021–2026`)

> **Cakupan Data & Keunggulan Baru:** Berbeda dari CFD `WTICO_USD`, dataset futures ini memiliki **100% real contract volume**: [CRUDEOIL_futures_1m_2021-01-01_2026-12-05.parquet](../../Data_market/CRUDEOIL_futures_1m_2021-01-01_2026-12-05.parquet) (`2,076,978` bar, `2021–2026`) dan [HEATINGOIL_futures_1m_2022-01-28_2026-12-05.parquet](../../Data_market/HEATINGOIL_futures_1m_2022-01-28_2026-12-05.parquet) (`1,207,582` bar, `2022–2026`). Semua uji memakai *causal forward-only HMM filter*, *out-of-sample split* ketat, dan simulasi *stop-loss/take-profit* **intra-bar 1 menit** dengan biaya futures realistis **`2 bps`** (`4 bps` untuk *pair trade*).

![Heating Oil Crack Spread & 4-Model HMM Upgrade](charts/cl_ho_crack_and_hmm_upgrade.png)

---

## 1. Heating Oil Crack Spread (`HO × 42 - CL`): Lead-Lag & Mean-Reversion Alpha (`2022–2026`)

Menggabungkan `1,252` hari perdagangan sejajar (`2022-01-28` s.d. `2026-12-04`):
- **Statistik Margin Kilang Distilat (`crack_usd = HO × 42 - CL`):**
  - Posisi terakhir (`2026-12-04`): **`$62.08/bbl`**, **`z_60d = -2.25`** (turun tajam dari puncak reli distilat; median 5 tahun `$38.10`, rentang `$17.69 – $117.64`).
  - Uji AR(1) `phi = 0.9917` (*half-life* `83.6` hari, Dickey-Fuller `t = -2.27` vs nilai kritis 5% `-2.86`) — artinya level `crack_usd` ber-reversi lambat antar musim, bukan *stationary* cepat harian.

### A. Bukti Empiris: Produk Kilang (`HO`) Memimpin Minyak Mentah (`CL`) Secara Mingguan
- **Skala Harian -> Mingguan (`N = 1,227 – 1,246` hari):** Saat `HO` mengungguli `CL` dalam 5 hari (`ho_minus_cl_5d = r_HO_5d - r_CL_5d`), return `CL` ke depan cenderung ikut terdorong naik signifikan:
  - **`CL` Forward 5 hari:** **`r = +0.1106` (`p = 0.0001`), Spearman `ρ = +0.1237` (`p = 0.0000`)**.
  - **`CL` Forward 20 hari:** **`r = +0.1372` (`p = 0.0000`), Spearman `ρ = +0.1155` (`p = 0.0000`)**.
  - Perubahan `crack_5d_chg` juga positif memimpin `CL` 1d (`r = +0.0678, p = 0.0166`) dan 20d (`r = +0.0845, p = 0.0030`).
- **Skala Intraday `1 Menit` (`N = 916,134` menit):** Sebaliknya di tingkat eksekusi 1 menit, **`CL` memimpin `HO`** (`corr(r_CL(t-1), r_HO(t)) = +0.0738` vs `HO -> CL` hanya `+0.0094`) karena buku order `CL` ~9–10× lebih likuid. Korelasi simultan `5m` kedua kontrak mencapai **`r = 0.7301`**.

### B. Hasil Strategi Walk-Forward `Crack Spread Mean-Reversion Pair` (`+0.5 HO / -0.5 CL` vs Reverse)
Masuk saat `|crack_z_60d| >= 1.5`, keluar saat `|crack_z_60d| < 0.25` (lagged `t-1 -> t`, biaya **`4 bps`** per pergantian):
- **Full `2022–2026` (`777` trade-days):** **`+57.30%`** (`CAGR +9.55%`, **`Sharpe 0.85`**, **`Max DD hanya -10.87%`**, `PF 1.21`, `p = 0.0573`).
- **In-Sample `2022–2023`:** **`+23.40%`** (`CAGR +11.30%`, `Sharpe 0.93`, `Max DD -8.98%`).
- **Out-of-Sample `2024–2026`:** **`+27.47%`** (`CAGR +8.43%`, **`Sharpe 0.80`**, **`Max DD -10.87%`**, `PF 1.19`).

---

## 2. Terobosan HMM: `Smoothed CL + HO Crack (EMA3)` Memecahkan Masalah Switching 1 Menit!

Kami menguji 4 arsitektur Gaussian HMM 4-state pada sampel identik (`Train: 2022–2024` `736` hari -> **Strict OOS `2025–2026` `496` hari**, *causal forward-only filter*):
1. **Model 1 (Classic Daily OHLC):** `[ret_cl, log_rv_20d, trend_20d]`
2. **Model 2 (`CL` 1m + Real Vol):** `[ret_cl, log_rv_5m, rs_skew, jump_share, real_vol_z]`
3. **Model 3 (`CL + HO` Crack 1m):** `[ret_cl, log_rv_5m, rs_skew, real_vol_z, crack_z_20d, crack_5d_chg]`
4. **Model 4 (`Smoothed CL + HO EMA3`):** Versi 3-hari causal EMA pada fitur 1m + fitur `crack_z_20d` & `crack_5d_chg`.

| Metrik OOS (`2025–2026`, `n = 496`) | M1 Classic OHLC | M2 `CL` 1m+Vol | M3 `CL+HO` Crack | **M4 Smoothed `CL+HO` EMA3** | Benchmark `CL` B&H |
|---|---:|---:|---:|---:|---:|
| **OOS Vol Forecast `R²`** | `0.144` | `0.154` | `0.229` | **`0.251` (+74% vs M1!)** | `—` |
| **Vol Forecast `Pearson r` / `Spearman ρ`** | `0.482 / 0.723` | `0.476 / 0.689` | `0.525 / 0.699` | **`0.547 / 0.735`** | `—` |
| **Vol Forecast QLIKE Loss (lebih kecil = lebih baik)** | `0.3801` | `0.5028` | `0.3831` | **`0.3703`** | `—` |
| **Tail-Risk Sep (`|Ret|>2.5%` State 3 vs State 0)** | `3.20×` (`46.5%` vs `14.5%`) | `2.68×` | `2.73×` | **`3.88×` (`48.9%` vs `12.6%`)** | `—` |
| **OOS Daily Switch Rate** | `5.2%` | `47.4%` (berisik) | `19.4%` | **`12.7%`** (jauh lebih stabil!) | `—` |
| **Naive Long Rule (`State 3 = 0x`) Sharpe** | **`0.70`** (`+37.1%`) | `-0.14` (`-12.8%`) | `-0.05` (`-6.9%`) | `0.01` (`-5.6%`) | `0.37` (`+13.6%`) |

### Penemuan Kritis di Balik Ekonomi State `Model 4`:
Mengapa `M4` mencetak **rekor `R² = 0.251`**, **`QLIKE` terbaik `0.3703`**, dan **`Tail Separation 3.88×`**, tetapi aturan alokasi naif (`State 3 = 0x` keluar pasar) hanya menghasilkan `Sharpe 0.01`?  
Lihat profil ekonominya pada grafik Panel D di atas:
- **State 0 (`30.0%` hari, `crack_z20 = -1.01`, `RV = 27.6%`):** Margin kilang lemah/kontraksi -> return rata-rata **`-8.0 bps/hari`**!
- **State 1 (`30.4%` hari, `crack_z20 = +1.09`, `RV = 28.4%`):** Tenang & margin kuat -> **`+5.1 bps/hari`**.
- **State 3 (`13.7%` hari, `crack_z20 = +1.49`, `RV = 55.6%`):** **"Crack Squeeze / Supply Shock Bull"** -> return rata-rata **`+30.2 bps/hari`** (dengan risiko ekor `48.9%`)!

Artinya, menambahkan `HO Crack` membuat HMM mengenali **krisis bullish ("tight refinery margin")** versus **pelemahan permintaan ("weak crack")** — berbeda dengan HMM harga klasik di mana State 3 selalu berisi *crash* bearish (`-3.0 bps`). Jadi pada `Model 4`, **State 3 bukan untuk dihindari total (`0x`), melainkan cocok untuk *vol-targeted long* atau *momentum* dengan stop ketat!**
- **Live Readout (`2026-12-03`, `CL $84.36`, `HO $3.5803`, `Crack $66.01`, `crack_z20 = -1.43`):** Model 4 (`91.6%`) sudah membaca pergeseran ke **State 0 (Weak-Crack / Defensif)** karena kontraksi *crack spread* (`z = -1.43` -> `-2.25` per `12-04`).

---

## 3. Lab Strategi Real-Volume VWAP & `CL+HO` (`IS: 2021–2023` vs `OOS: 2024–2026`, Net `2 bps`)

Simulasi eksekusi **1-minute intra-bar SL/TP** (konservatif SL dicek lebih dulu) dengan biaya futures `2 bps` (`0.02%`) *round-trip*:

| Strategi (`CL` / `CL+HO` 1m Futures) | Full Return (Trades) | IS (`21–23`) | **OOS (`24–26`)** | OOS Sharpe | OOS Max DD | Full `p-val` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Kalman-Divergent Fade` (`CL 2bps`)** | **`+79.36%`** (`599`) | `+31.50%` (`0.80`) | **`+36.39%`** | **`0.97`** | **`-9.51%`** | **`0.0306`** | **Pemenang Utama (Signifikan!)** |
| **`Kalman Fade + Session VWAP`** | **`+73.28%`** (`458`) | **`+47.38%` (`1.25`)** | `+17.57%` | `0.59` | `-12.89%` | **`0.0222`** | Sangat selektif (PF `1.28`) |
| `Kalman Fade + RVOL >= 1.0` | `+18.65%` (`258`) | `+22.99%` (`0.83`) | `-3.53%` | `-0.14` | `-14.50%` | `0.3252` | Filter RVOL melemah di OOS |
| `EIA 10:31 Vol-Exhaustion Fade` | `+10.11%` (`89`) | `+9.67%` (`0.88`) | `+0.40%` (`31` trd) | `0.07` | **`-4.80%`** | `0.1784` | Kuat 21–23, tipis di OOS |
| `HO-CL Pre-NY Diff Reversal` (`22–26`) | `-17.58%` (`776`) | `-31.09%` | `+19.59%` | `0.49` | `-20.81%` | `0.6915` | Tidak stabil antar rezim |
| `Pure Session VWAP ±2 SD MR` | `-36.39%` (`909`) | `-20.33%` | `-20.16%` | `-0.71` | `-22.12%` | `0.1193` | **Gagal total** (butuh arah Kalman) |

- **Futures `CL` (`2 bps`) vs CFD `WTICO_USD` (`4 bps`):** Dengan biaya futures lebih rendah dan data bursa NYMEX asli, **`Kalman-Divergent Fade` menembus signifikansi statistik penuh (`p = 0.0306`, `+79.36%`)** dan justru semakin tajam di **OOS `2024–2026`: Sharpe `0.97`, Calmar `1.15`, Max DD `-9.51%`, Profit Factor `1.26`**.
- **Efek Filter VWAP Institusional (`kalman_fade_plus_vwap`):** Menaikkan *profit factor* keseluruhan (`1.28` vs `1.23`, `p = 0.0222`) dan mendominasi `2021–2023` (`Sharpe 1.25`), tetapi di `2024–2026` versi polos tanpa syarat VWAP tetap menang lebih lebar (`+36.39%` vs `+17.57%`).

![Real-Volume Liquidity, Kyle's Lambda & Strategy Equity Curves](charts/cl_ho_vwap_strategies_and_liquidity.png)

---

## 4. Profil Likuiditas Real-Volume & Dampak Harga (*Kyle's Lambda*): `CL` vs `HO`

Mengukur `median(|ret_1m_bps| / volume) * 100` (estimasi *price impact* per 100 kontrak):
- **Jam Terbaik Eksekusi `CL`:** **`09:00 NY`** (`350.0` kontrak/menit, `13.06%` volume harian, dampak terendah **`2.056 bps / 100 kontrak`**), diikuti **`10:00 NY`** (`328.6` kontrak/menit, `2.126 bps`) dan **`14:00 NY`** settlement (`260.1` kontrak/menit, `2.235 bps`).
- **Jam Terbaik Eksekusi `HO`:** **`14:00 NY` (Settlement)** (`49.3` kontrak/menit, **`17.29%`** seluruh volume harian `HO`, dampak `13.63 bps / 100 kontrak`), disusul `09:00 NY` (`38.4` kontrak/menit, `17.73 bps`).
- **Peringatan Likuiditas Jam Asia (`18:00–02:00 NY`):** Pada pukul `19:00 NY`, dampak harga `CL` membengkak **7× lipat** (`14.14 bps/100`), sementara **`HO` menembus `94–121 bps/100`** (`~3` kontrak/menit!). Eksekusi *pair* `CL+HO` sebaiknya **selalu dilakukan pada jendela `09:00–14:30 NY`**.

---

## 6. Benchmark Objektif 10 Model & Peta Regim 2026 (1d vs 4h vs 1h)

![Objective OOS Benchmark Scorecard](charts/hmm_objective_benchmark_scorecard.png)

![2026 CL+HO Regimes 1d vs 4h](charts/cl_ho_2026_regimes_1d_vs_4h.png)
