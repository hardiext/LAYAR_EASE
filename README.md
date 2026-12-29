# LAYAR — Sistem Rekomendasi Film berbasis EASE

**LAYAR** adalah aplikasi web dan pipeline eksperimen *model-based collaborative filtering* menggunakan metode **EASE** (*Embarrassingly Shallow Autoencoders*, Steck 2019) pada dataset **MovieLens 100K**.

> **Catatan implementasi**: Repositori ini merupakan reimplementasi bersih berdasarkan spesifikasi `LAYAR_MASTER_PROMPT.md` dan acuan akademik `Laporan_Layar_EASE.pdf` (kode asli `Layar_Source.zip` tidak disertakan). Seluruh angka pembersihan data dan hasil evaluasi 5-fold yang dihasilkan oleh kode ini **MATCH** hingga 4 desimal terhadap laporan PDF. Lihat [docs/reproduksi.md](docs/reproduksi.md) untuk rincian lengkap.

## Struktur Proyek

```text
Layar/
├── ml/                        # ETL MovieLens 100K, EASE NumPy, MostPopular, penjelasan, evaluasi 5-fold, TMDB, Supabase sync
├── apps/api/                  # Backend FastAPI (Pydantic + Uvicorn) dengan adapter mode local & supabase
├── apps/web/                  # Frontend Next.js App Router (Temukan, Riwayat, Profil Selera, Evaluasi)
├── supabase/migrations/       # Migrasi SQL skema 9 tabel + indeks + RLS (0001_init_layar.sql)
├── tests/                     # Pengujian Python (pytest: preprocessing, EASE, evaluator, API, integrasi TMDB/Supabase)
├── data/raw/ml-100k/          # Dataset mentah MovieLens 100K (tidak di-commit)
├── data/processed/            # Hasil pembersihan deterministik & cache TMDB opsional (tidak di-commit)
├── ml/artifacts/              # Bobot EASE .npz + manifest.json terverifikasi hash (tidak di-commit)
├── hasil/                     # Keluaran eksperimen 5-fold (CSV, JSON, konfigurasi, grafik PNG)
├── docs/reproduksi.md         # Laporan audit reproduksi terhadap Laporan_Layar_EASE.pdf
├── docs/screenshots/          # Tangkapan layar desktop (1440×900) dan mobile (390×844)
├── scripts/start-demo.ps1     # Satu perintah praktis untuk memulai demo lokal (API + Web)
├── render.yaml                # Konfigurasi siap pakai deployment API ke Render (belum di-deploy)
└── apps/web/vercel.json       # Konfigurasi siap pakai deployment Web ke Vercel (belum di-deploy)
```

## Prasyarat (Windows PowerShell)

- **uv** (diuji pada `0.11.6` dan `0.13.12`) + Python `3.12`–`3.14` (diuji lokal pada `3.12.10` dan `3.14.3` + `NumPy 2.3.5`)
- **Node.js** (diuji pada `v24.11.1` dan `v24.22.0`) & **pnpm** (diuji pada `12.25.1` dan `12.31.0`; bila `pnpm` global belum aktif, gunakan `corepack pnpm`)
- Dataset MovieLens 100K di `data/raw/ml-100k/` (`u.data`, `u.item`, `u.genre`). Jika belum ada, unduh secara aman via:
  ```powershell
  uv run --frozen python -c "from pathlib import Path; from ml.data import download_movielens_100k; print(download_movielens_100k(Path('data/raw/ml-100k')))"
  ```

## A. Perintah yang Sudah Diuji Nyata di Windows PowerShell

Jalankan seluruh perintah berikut dari root repositori (`LAYAR_EASE`). Set `$env:LAYAR_DATA_MODE = "local"` untuk memastikan seluruh proses berjalan di mode lokal tanpa menulis ke layanan cloud.

### 1. Instalasi dependensi Python (`uv`) & Web (`pnpm`)

```powershell
$env:LAYAR_DATA_MODE = "local"
uv sync --frozen
pnpm --dir apps/web install --frozen-lockfile
```

> Catatan: bila `pnpm` belum terpasang secara global di `PATH`, ganti `pnpm` dengan `corepack pnpm` pada perintah di atas maupun perintah web di bawah.

### 2. Pembersihan data & pelatihan model demo EASE penuh

```powershell
.venv\Scripts\python.exe -m ml.train
```

Menghasilkan `data/processed/*` dan `ml/artifacts/manifest.json` (`99.684` rating bersih, `1.663` film kanonik, `55.198` rating positif).

### 3. Evaluasi 5-fold (seed 42, λ = 100)

```powershell
.venv\Scripts\python.exe -m ml.evaluate
```

Mengekspor `hasil/per_fold.csv`, `hasil/per_pengguna.csv`, `hasil/ringkasan.json`, `hasil/konfigurasi_eksperimen.json`, serta grafik perbandingan ke `hasil/`.

### 4. Validasi payload Supabase lokal (`--dry-run`)

```powershell
.venv\Scripts\python.exe -m ml.supabase_sync --dry-run
```

### 5. Jalankan demo lokal dengan satu perintah praktis

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start-demo.ps1
```

Atau jalankan di dua jendela PowerShell terpisah:

```powershell
# Terminal 1 — API FastAPI (http://127.0.0.1:8000)
.venv\Scripts\uvicorn.exe apps.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Web Next.js (http://localhost:3000)
pnpm --dir apps/web run dev
```

Buka **`http://localhost:3000`** untuk mengakses **Temukan**, **Riwayat**, **Profil Selera**, dan **Evaluasi**.

### 6. Seluruh tes, lint, typecheck, build produksi, & verifikasi visual

```powershell
# Python: lint + unit, evaluator, API, & integrasi TMDB/Supabase (15 tes)
.venv\Scripts\ruff.exe check ml apps/api tests
.venv\Scripts\pytest.exe -v

# Web: typecheck, lint, Vitest interaksi (3 tes), & build produksi offline
pnpm --dir apps/web run typecheck
pnpm --dir apps/web run lint
pnpm --dir apps/web run test
pnpm --dir apps/web run build

# Verifikasi Chrome headless (butuh API :8000 & Web :3000 aktif)
Set-Location apps\web; node scripts\verify-visual.mjs
```

---

## B. Perintah yang Disiapkan (Belum Dijalankan terhadap Layanan Remote)

Perintah berikut disiapkan dengan pengujian unit/mock lengkap, namun **belum dieksekusi terhadap layanan cloud/remote** karena kredensial privat (`SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `TMDB_API_KEY`) belum dikonfigurasi dan migrasi/deployment remote memerlukan izin eksplisit pemilik proyek:

1. **Migrasi & impor live Supabase PostgreSQL**:
   - Jalankan [supabase/migrations/0001_init_layar.sql](supabase/migrations/0001_init_layar.sql) pada SQL Editor Supabase atau `supabase db push`.
   - Setel `SUPABASE_URL` dan `SUPABASE_SERVICE_ROLE_KEY` pada `.env` backend (jangan commit `.env`), lalu jalankan:
     ```powershell
     .venv\Scripts\python.exe -m ml.supabase_sync
     ```
   - Jalankan API dalam mode Supabase secara eksplisit:
     ```powershell
     $env:LAYAR_DATA_MODE = "supabase"
     .venv\Scripts\uvicorn.exe apps.api.main:app --host 127.0.0.1 --port 8000
     ```
2. **Pengayaan metadata TMDB opsional** (tidak memengaruhi skor atau peringkat EASE):
   ```powershell
   $env:TMDB_API_KEY = "<kunci-tmdb-anda>"
   .venv\Scripts\python.exe -m ml.tmdb --limit 50
   ```
   Bila metadata TMDB tersedia, atribusi TMDB otomatis ditampilkan. Bila tidak tersedia atau kecocokan ambigu, aplikasi memakai poster tipografi bawaan tanpa meminjam poster film lain.
3. **Deployment Cloud**:
   - Backend API ke **Render** menggunakan [render.yaml](render.yaml).
   - Frontend Web ke **Vercel** menggunakan [apps/web/vercel.json](apps/web/vercel.json) dengan `NEXT_PUBLIC_API_BASE_URL` diarahkan ke URL Render.

---

## Panduan Akademik, Reproduksi, & Keterbatasan

- **Cara mengulang eksperimen**: Jalankan `.venv\Scripts\python.exe -m ml.evaluate`. Pembagian 5-fold bersifat deterministik (`numpy.random.default_rng(42)`, pengurutan stabil `(user_id, movie_id)`, pemisahan positif 4–5 vs non-positif 1–3 per pengguna, distribusi round-robin berlanjut).
- **Perbedaan Hit Rate@10 vs Precision@10**:
  - **Hit Rate@10 (`86,27%`)**: proporsi pengguna uji yang menerima **minimal satu** film relevan di 10 besar.
  - **Precision@10 (`25,72%`)**: proporsi rata-rata film relevan di dalam daftar 10 rekomendasi (setara ~`2,57` film relevan dari 10 film).
- **Keterbatasan split acak**: Evaluasi 5-fold acak per pengguna mengukur akurasi rekonstruksi interaksi yang disembunyikan, belum mengukur prediksi kronologis masa depan (*temporal split*) maupun pengguna baru tanpa riwayat (*cold-start* murni).
