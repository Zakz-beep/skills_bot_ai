# Hermes Agent — Telegram Max Potential Guide

Panduan lengkap untuk mengaktifkan dan memaksimalkan **Hermes Agent** di Telegram dengan seluruh quant skills (`Alpaca Options`, `Hyperliquid`, `Yahoo OHLCV`, `Macro`, `SQLite DB`).

---

## 1. Buat Bot Telegram & Ambil ID
1. Buka **[@BotFather](https://t.me/BotFather)** di Telegram → kirim `/newbot` → simpan **`TELEGRAM_BOT_TOKEN`**.
2. Buka **[@userinfobot](https://t.me/userinfobot)** → kirim `/start` → catat angka **`Id`** kamu untuk **`TELEGRAM_ALLOWED_USERS`** dan **`TELEGRAM_HOME_CHANNEL`**.

---

## 2. Jalankan Setup Personalization
Jalankan script installer dari repo ini:
```powershell
powershell -ExecutionPolicy Bypass -File "d:\Pribadi project\alpaca-options-quant\hermes\setup_hermes.ps1"
```
Script ini otomatis menyiapkan di `C:\Users\<USER>\.hermes\`:
- `config.yaml` (streaming edit real-time, auto-cleanup progress bubbles, persistent memory, external skills dirs, full `hermes-telegram` toolset).
- `SOUL.md` & `memories/USER.md` (persona quant research mobile-first, bilingual ID/EN, guardrails anti-halusinasi).
- `.env` (dari template, tidak menimpa file yang sudah ada).
- `skills/` (sync semua 5 quant & DB skills).

Lalu isi `~/.hermes/.env`:
```env
OPENROUTER_API_KEY=sk-or-...   # atau ANTHROPIC_API_KEY / GEMINI_API_KEY
TELEGRAM_BOT_TOKEN=123456:ABC...
TELEGRAM_ALLOWED_USERS=123456789
TELEGRAM_HOME_CHANNEL=123456789
```

---

## 3. Jalankan Hermes Telegram Gateway
```powershell
& "C:\Users\Akbar Alviansyah\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe" "C:\Users\Akbar Alviansyah\AppData\Local\hermes\hermes-agent\cli.py" gateway run
```
*(Catatan: jika `hermes.exe` mengalami error `uv trampoline`, gunakan `venv\Scripts\python.exe ... cli.py` di atas — langsung jalan tanpa launcher.)*

---

## 4. Fitur Maksimal di Telegram
- **Live Streaming & Mobile-Clean Chat**: `streaming.enabled: true` + `cleanup_progress: true` membuat balasan muncul real-time dan gelembung status sementara otomatis terhapus setelah jawaban final terkirim.
- **One-Shot Quant Analysis**:
  - *"Analisis lengkap options SPY (GEX, skew, eSSVI, Heston)"*
  - *"Cek funding APR, OI, dan OHLCV 1h BTC, ETH, SOL, xyz:TSLA di Hyperliquid"*
  - *"Cek macro regime hari ini: VIX, 10Y-3M spread, DXY, GLD, BTC"*
  - *"Inspect tabel di database `d:\Pribadi project\Hydra_Project\python\data\...`"*
- **Voice Note & Screenshot Vision**:
  - Kirim **Voice Note** ke bot → Hermes transkripsi (STT) dan eksekusi perintahmu.
  - Kirim **Screenshot chart / options chain** → Hermes analisis visual + cross-check ke data live.
- **Scheduled Cron Briefings (Auto-Push ke Telegram)**:
  - Chat langsung ke bot: *"Buatkan cron setiap hari kerja jam 20:00 WIB untuk jalankan macro snapshot + GEX SPY dan kirim ringkasannya ke chat ini."*
- **Slash Commands di Telegram**:
  - `/new` atau `/reset` — reset sesi (memori penting otomatis disimpan ke `MEMORY.md`)
  - `/model` — ganti model LLM on-the-fly
  - `/skills` — lihat daftar skills aktif
  - `/cron` — lihat/kelola jadwal otomatis
  - `/status` — cek status sesi & gateway
