# Riset Kuantitatif Mendalam: US Natural Gas (`NG=F` Ecosystem, 2023–2026)

> **Catatan Metodologi & Provenance:** Seluruh temuan berasal dari data riil (`Yahoo Finance` 1d/1h & kurva futures 2027, `EIA.gov` 6 seri storage regional, `CFTC Socrata` Disaggregated COT kode `023651`, serta `Open-Meteo` Archive, `previous-runs-api`, ECMWF & GFS). Tidak ada data sintetis. Semua uji strategi *walk-forward* dipisah ketat **In-Sample (`2023–2024`) vs Out-of-Sample (`2025–2026`)**, memakai tanggal rilis aktual (*Friday 15:30 NY* untuk COT, *Thursday 10:30 NY* untuk EIA) dan biaya transaksi.

![Deep Fundamentals, Curve, COT & Regional Storage](charts/natgas_deep_fundamentals_cot_curve.png)

---

## 1. Struktur Kurva Forward 2027, Efek Roll Expiry, dan Realitas Decay ETF vs Saham

### A. Kurva NYMEX 2027 (per `2026-12-04`)
Kurva Henry Hub menunjukkan transisi tajam dari **winter backwardation cliff** menuju **summer-to-winter contango**:
- **Puncak Musim Dingin (`Jan27` / `NGF27`):** **`$3.584`** -> **`Feb27` (`NGG27`):** **`$3.132`**
- **Tebing Musim Semi (`Mar27` / `NGH27`):** **`$2.409`** -> **`Apr27` (`NGJ27`):** **`$2.367`**
- **Kenaikan Menuju Musim Dingin Berikutnya:** `May27 $2.432` -> `Jul27 $2.849` -> `Oct27 $2.997` -> `Nov27 $3.268` -> **`Dec27 $3.909`**
- **Spread "Widowmaker" (`H27 - J27`):** Saat ini hanya **`+$0.042/MMBtu`** (rentang 1 tahun `+$0.021` s.d. `+$0.468`, std `0.106`). Sementara selisih **`Jan27 - Apr27` (`F27 - J27`)** mencapai **`+$1.217/MMBtu`** (`-34%` penurunan terstruktur dari Januari ke April jika tidak ada kejutan dingin akhir musim).

### B. Efek Jendela Expiry Bulanan (`Tanggal 24–28`) pada `NG=F`
Kontrak depan NYMEX berakhir 3 hari kerja sebelum tanggal 1 bulan pengiriman. Membandingkan jendela *expiry/roll* (`n = 160` hari) vs hari biasa (`n = 827` hari) sepanjang `2023–2026`:
- **Mean Daily Range:** **`6.44%`** vs `5.71%` (`Welch t-test p = 0.0218` — signifikan secara statistik).
- **Annualized Volatility:** **`81.8%`** vs `76.1%`.
- **Frekuensi Lonjakan Ekstrem (`|return| > 8%`):** **`8.12%`** vs `4.96%` (**1,64× lebih sering** saat jendela *expiry*).

### C. Kenapa ETF Komoditas Hancur Sementara Saham Gas Menang (`2023–2026`)
Data memakai `adjclose` Yahoo Finance (memperhitungkan *reverse split*, dicek tidak ada lonjakan split palsu).

| Instrumen | Kategori | Total Return | CAGR | Ann. Vol | Sharpe | Max DD | Beta vs `NG=F` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`NG=F`** | Front Futures | `-10.13%` | `-2.69%` | `77.09%` | `0.36` | `-66.18%` | `1.000` |
| **`UNG`** | Front-Month ETF | **`-80.44%`** | `-34.15%` | `58.52%` | `-0.42` | `-82.99%` | `0.604` |
| **`UNL`** | 12M Equal-Weight Strip ETF | **`-67.17%`** | `-24.81%` | `33.98%` | `-0.67` | `-68.77%` | `0.330` |
| **`BOIL`** | +2x Daily Leveraged Bull | **`-99.38%`** | `-72.79%` | `105.82%` | `-0.68` | **`-99.47%`** | `1.072` |
| **`KOLD`** | -2x Daily Inverse Bear | `+73.22%` | `+15.11%` | `106.18%` | `0.67` | **`-84.34%`** | `-1.074` |
| **`EQT`** | Saham Produsen Gas AS | **`+67.20%`** | `+14.07%` | `34.61%` | `0.55` | `-31.62%` | `0.192` |
| **`LNG`** | Saham Eksportir LNG (Cheniere) | **`+140.24%`** | **`+25.16%`** | **`27.72%`** | **`0.95`** | **`-24.87%`** | `0.046` |

> [!WARNING]
> **Mitos Terpatahkan tentang `UNL` & `KOLD`:**
> 1. **Bahkan `UNL` (strip 12 bulan) turun `-67.17%`** sepanjang 2023–2026 karena hampir seluruh kurva mengalami penyesuaian ke bawah dan biaya *contango*.
> 2. **`BOIL` hampir punah (`-99.38%`, Max DD `-99.47%`)**, sementara **`KOLD`** walaupun untung `+73.22%` berkat runtuhnya `UNG`, tetap mencatat **Max Drawdown `-84.34%`** dengan volatilitas `106.18%` akibat *daily volatility drag* ($\sigma^2$ bleed).
> 3. Untuk eksposur multi-bulan, **saham produsen berbiaya rendah (`EQT`)** atau **infrastruktur ekspor LNG (`LNG`)** jauh mengungguli seluruh produk ETF futures.

---

## 2. Cuaca Ekstrem (*Wellhead Freeze-Offs*), *Power Burn*, dan Revisi *Forecast* Kausal

### A. Asimetri *Supply Freeze-Off* vs Pencairan (*Thaw Reversal*)
Menggunakan ambang suhu dingin sumur gas di **Permian (`Midland TX <= -4°C`)** dan **Appalachia (`Pittsburgh PA <= -12°C`)** selama musim dingin (`Nov–Mar`, `2023–2026`):
- **Hari *Freeze-Off* (`n = 36`) vs Hari Dingin Normal (`n = 355`):**
  - Volatilitas tahunan meledak **2,86× lipat**: **`210.8%`** vs `73.7%`.
  - Probabilitas lonjakan **`> +5%` dalam sehari** naik 2× lipat: **`27.78%`** vs `13.24%`.
  - Return rata-rata harian saat *Permian Freeze-Off* (`n = 22`): **`+1.841%`**.
  - **TEMUAN KRUSIAL ("Buy the Freeze, Sell the Thaw"):** Return kumulatif **3 hari setelah hari *freeze-off*** justru berbalik negatif tajam: **`-3.83%`** (semua *freeze*) dan **`-5.30%`** (setelah *Permian freeze*), dibandingkan `+0.11%` pada hari musim dingin biasa. Pasar selalu *overshoot* di puncak ketakutan gangguan pasokan lalu langsung mencair saat ramalan kembali normal.

### B. *Summer Power Burn* (`Jun–Sep`)
Perubahan `CDD` 5 harian di hub selatan (`Houston/Dallas/Atlanta`) tidak punya korelasi linear yang kuat dengan return `NG=F` 5 harian (`n = 337, r = -0.078, p = 0.151`), baik saat storage ketat (`<5% surplus`, `n = 77, r = -0.074`) maupun longgar (`>=5%`, `n = 260, r = -0.083`). Kenaikan suhu musim panas jauh lebih halus dan cepat diserap pasar ketimbang *freeze-off* musim dingin.

### C. Revisi *Forecast* Cuaca Kausal (`previous-runs-api`, `2025–2026`)
Untuk menghindari bias *hindsight*, kami membandingkan revisi `HDD` untuk target hari $T+k$ yang diterbitkan pada hari $T$ versus prakiraan kemarin ($T-1$) untuk target yang sama (Chicago & New York, `n = 481` hari total, `n = 182–183` hari `Nov–Mar`):
- **Repricing Hari yang Sama (`T`):** Revisi 3 hari kumulatif (`winter_3d_rev_same_day`, `n = 182`) berkorelasi signifikan **`r = +0.164` (`p = 0.0272`)**, dan revisi harian musim dingin punya Spearman **`ρ = +0.147` (`p = 0.0473`)**.
- **Efek Lag Hari Berikutnya (`T -> T+1`):** Korelasi jatuh ke `r = +0.067` (`p = 0.367`).
- **Pembuktian Efisiensi Pasar:** Strategi *contemporaneous* (memakai revisi hari `T` pada hari `T`) menghasilkan `+346.65%` gross (`Sharpe 2.10, p = 0.0038`), namun jika ditunda masuk pada penutupan hari `T` untuk hari `T+1` (*strictly lagged net 3 bps*), returnnya turun menjadi **`+5.26%` (`Sharpe 0.27, p = 0.7072`)**. Artinya seluruh kejutan run model cuaca (`00z`/`12z`) hampir **100% langsung di-price-in di hari yang sama**.

### D. Pembacaan Cuaca Live 14 Hari (`2026-12-05` s.d. `2026-12-18`)
- **`ECMWF`:** **`189.9` HDD** vs **`GFS`:** **`166.8` HDD** — model Eropa lebih dingin **`+23.1 HDD`** dibanding model AS.
- Namun **belum ada ancaman *wellhead freeze-off*** dari kedua model (`0` hari Permian `<= -4°C` atau Appalachia `<= -12°C`; suhu minimum Permian `-1.6°C ECMWF` / `+2.9°C GFS`, Appalachia `-5.4°C ECMWF` / `-4.3°C GFS`).

![Microstructure, Weather Revisions, Weekend Gaps & Walk-Forward Lab](charts/natgas_deep_microstructure_strategies.png)

---

## 3. Paradoks Posisi Spekulan CFTC COT (`2020–2026`) & Setup Desember 2026

Laporan mingguan CFTC *Disaggregated Futures* (`023651`, `361` minggu) diselaraskan ketat dengan tanggal publikasi **Jumat `15:30 NY`**.

- **Posisi Terbaru (`2026-12-01`, rilis `2026-12-04`):**
  - Open Interest: **`1,596,726`** kontrak.
  - Managed Money (Hedge Funds / CTA): **`169,901` Long** vs **`420,550` Short** = **`-250,649` Net Short** (**`-15.70%` OI**, z-score 2 tahun **`z = -2.82`**, **persentil ke-1**!).
  - Producer/Merchant: **`+20,638` Net Long** (hedger komersial berada di sisi beli sementara dana spekulatif sangat agresif short).

> [!IMPORTANT]
> **Jangan Asal Beli hanya karena "Short Terlalu Ramai"!**
> Historis `2020–2026` membantah aturan *contrarian* naif:
> - **Crowded Short (`z <= -1.25`, `n = 53`):** Forward 20d rata-rata `+0.90%` (`54.7%` positif), tapi Forward 40d **`-7.29%`** (`34.0%` positif).
> - **Crowded Short saat Musim Dingin (`Nov–Feb`, `n = 21`):** Forward 20d **`-5.97%`** dan Forward 40d **`-19.79%`** (`23.8%` win rate)! Penyebabnya: spekulan menekan posisi short saat musim dingin hangat/surplus besar di mana *roll yield* terus menggerogoti harga.
> - **TETAPI Risiko Whipsaw Sangat Brutal:** Rata-rata lonjakan naik maksimal dalam 20 hari ke depan (`max_upside_mean_pct`) saat *crowded short* mencapai **`+19.72%`** (`+18.69%` di musim dingin). Jadi *crowded short* memicu **reli penutupan posisi (*short squeeze*) singkat hingga `+19%` di tengah tren turun struktural**.
> - **Neutral Regime (`n = 247`):** Satu-satunya rezim sehat dengan win rate tinggi: Forward 40d **`+8.02%` (`63.0%` positif)**.

---

## 4. Anatomi Penyimpanan Regional EIA (`South Central` sebagai Indikator Awal)

Memecah data `eia.gov` ke 5 wilayah produksi & konsumsi (`2023–2026`, `n = 205` rilis) menghasilkan penemuan paling praktis dalam laporan ini:

| Wilayah EIA | Stok (`2026-11-27`) | Surplus vs 5Y Avg | Korelasi Level Harga | Tightening 4w -> Return 20d Fwd |
|---|---:|---:|---:|---:|
| **South Central (`r33`)** | `1,257.0 Bcf` | **`+8.0 Bcf (+0.64%)`** | `r = -0.603` (`p = 0.0`) | **`r = +0.218 (p = 0.0019)`** |
| **Lower 48 Total (`r48`)** | `3,834.0 Bcf` | `+126.8 Bcf (+3.42%)` | `r = -0.681` (`p = 0.0`) | `r = +0.187 (p = 0.0078)` |
| **Midwest (`r32`)** | `1,104.0 Bcf` | `+37.6 Bcf (+3.53%)` | **`ρ = -0.767`** (`p = 0.0`) | `r = +0.086 (p = 0.2242)` |
| **East (`r31`)** | `915.0 Bcf` | `+44.0 Bcf (+5.05%)` | `r = -0.629` (`p = 0.0`) | `r = +0.055 (p = 0.4376)` |
| **Mountain (`r34`)** | `259.0 Bcf` | `+17.0 Bcf (+7.02%)` | `r = -0.185` (`p = 0.0078`) | `r = +0.116 (p = 0.1022)` |
| **Pacific (`r35`)** | `299.0 Bcf` | `+19.6 Bcf (+7.02%)` | `r = +0.144` (`p = 0.0394`) | `r = +0.094 (p = 0.1852)` |

**Mengapa `South Central` (`r33`) Memimpin Return 20 Hari ke Depan (`r = +0.218`, `p = 0.0019`)?**  
South Central menampung kubah garam (*salt cavern storage* dengan kecepatan injeksi/penarikan tinggi), titik pengiriman fisik **Henry Hub**, serta terminal ekspor **LNG Teluk Meksiko**. Saat ini total Lower-48 masih surplus `+3.42%`, **tetapi South Central hampir seimbang sempurna (`+0.64%` / `+8 Bcf`)**.

---

## 5. Mikrostruktur 24 Jam & Risiko Gap Akhir Pekan Minggu `18:00 NY`

Analisis `14,521` bar 1 jam `NG=F` (`2025–2026`):
- **Jam Likuiditas & Volatilitas Puncak:** **`08:00–10:00 NY`** (`08:00` range `2.004%`, `09:00` puncak volume `22,126` kontrak/jam, `10:00` katalis EIA), serta lonjakan kedua di **`14:00 NY` (NYMEX Settlement)** dengan volume `21,091` kontrak.
- **Zona Berbahaya (`18:00 NY` Open Globex):** Volume rata-rata cuma **`575` kontrak/jam** dengan autokorelasi jam berikutnya **`-0.201`** (*whipsaw* tipis).
- **Risiko Gap Akhir Pekan (`92` Akhir Pekan `2025–2026`):**
  - Rata-rata `|Gap|` Minggu `18:00 NY` vs Jumat penutupan = **`2.52%`** (`p90 = 5.12%`, **rekor ekstrem `+33.42%`**!).
  - Pada musim dingin (`Nov–Mar`), rata-rata `|Gap|` akhir pekan mencapai **`4.06%`** (`vs 1.38%` di luar musim dingin).
  - Namun setelah gap terbuka pada Minggu sore, pergerakan hingga penutupan Senin `16:00 NY` adalah **lempar koin 50/50** (untuk gap `>= 1.5%`, `n = 46`: *Continuation* `+0.04%` net `p = 0.9507`, *Fade* `-0.16%` net `p = 0.8013`).

---

## 6. Valuasi Lintas Aset: Rasio Minyak/Gas (`CL/NG`) & Spread LNG Global (`TTF=F`)

1. **Rasio WTI / Henry Hub (`CL=F / NG=F`, `2020–2026`, `n = 1,682` hari):**
   - Posisi saat ini **`23.20×`** (sedikit di atas median historis **`21.42×`**, jauh di atas paritas termal `~5.8×`; rentang `p10 = 13.50×`, `p90 = 34.15×`).
   - **Mean Reversion Kuat pada Ekstrem:** Saat gas sangat murah (`CL/NG >= 35×`, `n = 143` hari), return forward 60 hari `NG=F` rata-rata **`+28.02%` (`88.8%` positif!)**. Sebaliknya saat gas relatif mahal (`CL/NG <= 18×`, `n = 536`), forward 60 hari rata-rata **`-12.12%` (`31.0%` positif)**. Saat ini di `23.2×`, posisi valuasi **netral**.
2. **Eropa (`TTF=F`) vs Henry Hub (`NG=F`):**
   - `TTF=F` saat ini **`€81.45/MWh` (`~$25.81/MMBtu` pada `EURUSD 1.0813`)**, menciptakan selisih arbitraj LNG **`+$22.15/MMBtu`** di atas `NG=F` (`$3.66`).
   - Namun korelasi harian `TTF` dan `NG` tergolong lemah (`r = 0.149`, median rolling 60d `0.142`, tanpa efek *lead-lag* harian `r ~ 0`). Pasar gas AS masih didominasi keseimbangan domestik & cuaca Amerika Utara sebelum kapasitas ekspor LNG baru mempererat keterhubungannya.

---

## 7. Lab Strategi Walk-Forward (`IS: 2023–2024` vs `OOS: 2025–2026`, Net Biaya)

Semua sinyal dibentuk ketat pada penutupan `t-1` (biaya `3 bps` per sisi / `6 bps` PP di futures; penalti *short borrow* `3%/th` diuji pada pasangan ETF).

| Strategi | Periode Uji | Trades | Total Ret | CAGR | Ann. Vol | Sharpe | Max DD | `p-val` | Catatan Jujur |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Benchmark `NG=F` Buy & Hold** | Full `23–26` | 988 | `-19.91%` | `-5.51%` | `77.26%` | `0.33` | `-66.18%` | `0.5196` | *Drawdown* tidak layak |
| **A. Sunday Gap `>=1.5%` Cont.** | Full `25–26` | 46 | `-2.31%` | `-1.21%` | `20.88%` | `0.04` | `-17.22%` | `0.9507` | Lempar koin (50% WR) |
| **B. Vol-Target `35%` + EIA/COT/Wx** | IS `23–24` | 207 | **`+47.13%`** | `+21.34%` | `20.06%` | **`1.06`** | `-11.26%` | `0.1338` | Bagus di IS... |
| **B. Vol-Target `35%` + EIA/COT/Wx** | **OOS `25–26`** | 174 | **`-22.04%`** | `-12.13%` | `21.82%` | **`-0.48`** | `-46.75%` | `0.5053` | **Gagal di OOS!** |
| **C. Winter Forecast Rev (Same-Day)** | `25–26` (non-kausal) | 105 | `+346.65%` | `+117.98%` | `40.80%` | `2.10` | `-15.66%` | `0.0038` | Bukti *same-day pricing* |
| **C. Winter Forecast Rev (Lag 1d Net)** | **Kausal `25–26`** | 144 | `+5.26%` | `+2.70%` | `41.85%` | `0.27` | `-42.99%` | `0.7072` | Terlambat jika tunggu close |
| **D. Pair `Long UNL / Short UNG`** | Full `23–26` (50/50 gross) | 983 | `-0.46%` | `-0.12%` | `14.41%` | `0.06` | `-18.64%` | `0.8997` | Beta tidak imbang; |
| **D. Pair Beta-Matched (Net 3% fee)** | Full `23–26` | 984 | **`-22.36%`** | `-6.28%` | `7.46%` | `-0.83` | `-22.90%` | `0.1008` | `UNL` sendiri jebol `-67%` |

### Mengapa Strategi B Gagal di OOS (`2025–2026`)?
Hasil ini memberi pelajaran riset yang sangat berharga: aturan `+1` untuk membeli `NG=F` setiap kali spekulan `mm_z <= -1.0` memang mencetak Sharpe `1.06` di `2023–2024`, tetapi **hancur di `2025–2026` (`-22.04%`)** karena fenomena yang kita buktikan di Pilar 3 — *crowded short* di musim dingin justru sering terus tertekan (`-19.79%` dalam 40 hari)!

---

## Ringkasan Taktis Live (Per `5 Desember 2026`)

| Dimensi | Kondisi Saat Ini | Implikasi Kuantitatif |
|---|---|---|
| **Harga & Kurva** | `NG=F $3.584`, `H27-J27 +$0.042`, `F27-J27 +$1.217` | Kontrak Jan27 sudah membawa premi musim dingin penuh dibanding Mar/Apr. |
| **Stok EIA Regional** | Lower-48 `+3.42%`, **South Central `+0.64%` (`+8 Bcf`)** | Nasional masih sedikit surplus, tetapi hub Teluk/LNG nyaris netral (indikator terkuat 20d ke depan). |
| **Posisi Spekulan COT** | **`-250,649` Net Short (`z = -2.82`, 1st pctile)** | Ekstrem bearish: tren dingin tipis/normal dapat terus menekan, **tetapi** rawan *short squeeze* mendadak `~18–20%`. |
| **Cuaca 14 Hari** | `ECMWF 189.9 HDD` vs `GFS 166.8 HDD` (**`+23.1 HDD`**), 0 *freeze-off* | Ada divergensi model Eropa lebih dingin dari AS — pemicu utama potensi *short-covering* jika GFS ikut bergeser dingin di awal minggu. |
| **Valuasi Lintas Aset** | `CL/NG = 23.20×`, `TTF - NG = +$22.15/MMBtu` | Netral secara historis; jauh dari zona murah ekstrem (`>=35×`). |
| **Sinyal Praktis** | Hindari `UNG`/`BOIL` jangka panjang; waspadai gap Minggu `18:00 NY` (`~4.1%` di winter) | Jika ingin bertaruh struktural jangka menengah tanpa *roll drag*, saham produsen (`EQT`) atau ekspor (`LNG`) secara historis jauh lebih efisien. |
