# WTI vs. EIA Weekly Oil Inventories Research (2023–2025)

Folder ini berisi pipeline data *read-only*, dataset bersih (2023–2025, `N = 157` rilis mingguan), hasil pengujian ekonometrika, dan grafik diagnostik hubungan harga minyak mentah **WTI (`CL=F`)** terhadap laporan **EIA Weekly Petroleum Status Report**.

## Struktur File
- `fetch_data.py` — Menarik data historis kalender energi AS (EIA Headline, Cushing, Gasoline, Distillate, Refinery Utilization, Imports/Exports, dan API Selasa sore), tabel resmi `eia.gov` (`WCESTUS1` & Cushing `W_EPC0_SAX_YCUOK_MBBL`), serta seri harga harian & intraday 1 jam (`CL=F`, `BZ=F`, `USO`, `DX-Y.NYB`).
- `analyze_eia_wti.py` — Menjalankan regresi OLS dengan *HC1 robust standard errors*, uji korelasi linear/non-linear (Pearson, Spearman, Distance Correlation `dCor`), dekomposisi dua-tahap API-ke-EIA, analisis rezim tahunan, dan uji kelangkaan stok Cushing.
- `plot_charts.py` — Menghasilkan grafik diagnostik di `charts/`.
- `data/eia_crude_inventories_2023_2025.csv` — 157 baris rilis mingguan EIA (Forecast, Actual, Previous, Surprise, Cushing, BBM, API).
- `data/eia_wti_event_study_2023_2025.csv` — Dataset gabungan lengkap inventori + return WTI/Brent/USO/DXY harian & intraday.
- `data/eia_wti_analysis_results.json` — Seluruh metrik statistik terstruktur.
