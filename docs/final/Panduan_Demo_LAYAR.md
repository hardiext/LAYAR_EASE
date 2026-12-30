# Panduan Demonstrasi Lokal — LAYAR EASE

Dokumen ini memandu tim menjalankan dan mendemonstrasikan aplikasi **LAYAR** secara lokal (100% offline setelah dependensi dan dataset tersedia) pada dua konfigurasi model yang terpisah secara eksplisit: **Model Baseline Historis (`λ = 100`, bawaan)** dan **Model Demonstrasi Akhir (`λ = 200`, jalur presentasi yang direkomendasikan bila artefak `ml/artifacts/final/` telah dibangun)**.

---

## 1. Prasyarat & Instalasi

- **Python** `3.12+` dan **uv** (`0.11+`)
- **Node.js** `24+` dan **pnpm** (`12+`, atau gunakan `corepack pnpm` bila `pnpm` belum ada di `PATH`)
- Jalankan dari root repositori (`LAYAR_EASE`) pada Windows PowerShell:

```powershell
$env:LAYAR_DATA_MODE = "local"
uv sync --frozen
corepack pnpm --dir apps/web install --frozen-lockfile
```

## 2. Persiapan Dataset & Pelatihan Kedua Model

```powershell
# Unduh MovieLens 100K bila data/raw/ml-100k/ belum lengkap
uv run --frozen python -c "from pathlib import Path; from ml.data import download_movielens_100k; print(download_movielens_100k(Path('data/raw/ml-100k')))"

# 1. Model Baseline Historis (λ = 100, bawaan) -> ml/artifacts/
uv run --frozen python -m ml.train

# 2. Model Demonstrasi Akhir (CV internal 5-fold seed 142 memilih λ = 200) -> ml/artifacts/final/
uv run --frozen python -m ml.select_final_model
```

---

## 3. Dua Prosedur Startup PowerShell (Pilih Satu Mode per Sesi)

> **Penting**: Nilai `model_version` (`1.0.0`) sama untuk kedua artefak; selalu verifikasi `lambda_reg` pada `/health` dan footer aplikasi sebelum mulai mendemokan.

### Jalur A — Model Demonstrasi Akhir (`λ = 200`, Direkomendasikan untuk Presentasi)

```powershell
# Terminal 1 — Backend API FastAPI (http://127.0.0.1:8000) dengan model akhir λ = 200
$env:LAYAR_DATA_MODE = "local"
$env:LAYAR_ARTIFACTS_DIR = "ml/artifacts/final"
uv run --frozen uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Terminal 2 — Frontend Web Next.js (http://localhost:3000)
corepack pnpm --dir apps/web run dev
```

### Jalur B — Model Baseline Historis (`λ = 100`, Konfigurasi Bawaan)

Jika sesi PowerShell sebelumnya pernah menyetel `LAYAR_ARTIFACTS_DIR`, **hapus variabel lingkungan tersebut terlebih dahulu** agar server memuat `ml/artifacts/` (`λ = 100`):

```powershell
# Terminal 1 — Backend API FastAPI (http://127.0.0.1:8000) dengan baseline historis λ = 100
$env:LAYAR_DATA_MODE = "local"
Remove-Item Env:LAYAR_ARTIFACTS_DIR -ErrorAction SilentlyContinue
uv run --frozen uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Terminal 2 — Frontend Web Next.js (http://localhost:3000)
corepack pnpm --dir apps/web run dev
```

### Verifikasi Model Aktif Sebelum Demo

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Pastikan `status = ok`, `data_mode = local`, `artifacts_loaded = True`, `evaluation_loaded = True`, serta `lambda_reg = 200` (Jalur A) atau `100` (Jalur B). Buka **`http://localhost:3000`** dan pastikan footer menampilkan `λ` yang sama persis.

---

## 4. Perbandingan Kasus Uji Terverifikasi (Jalur A `λ = 200` vs Jalur B `λ = 100`)

| Kasus Uji | Model Akhir (`λ = 200`, Jalur A) | Baseline Historis (`λ = 100`, Jalur B) |
| --- | --- | --- |
| **ID `1`** (Top-1) | `Schindler's List` · skor **`0,5670`** (`0,56696161`) | `Schindler's List` · skor **`0,4767`** (`0,47672437`) |
| **ID `42`** (Top-1) | `The Rock` (ID `117`) · skor **`0,6849`** (`0,68490531`) | `The Rock` (ID `117`) · skor **`0,6285`** (`0,62852471`) |
| **Penjelasan ID `42` → *The Rock*** | #1 `A Time to Kill` (`+0,0592`), #2 `Mission: Impossible` (`+0,0542`), #3 `Independence Day (ID4)` (`+0,0498`); positif `+0,9822`, negatif `-0,2973`, total `0,6849` | #1 `A Time to Kill` (`+0,0750`), #2 `Mission: Impossible` (`+0,0658`), #3 `Executive Decision` (`+0,0510`); positif `+1,1624`, negatif `-0,5339`, total `0,6285` |
| **ID `685`** (Fallback) | `Berdasarkan popularitas` · #1 `Star Wars` (`501 pengguna`) | `Berdasarkan popularitas` · #1 `Star Wars` (`501 pengguna`) |
| **ID `9999`** (Invalid) | HTTP `404` · hasil lama langsung dibersihkan | HTTP `404` · hasil lama langsung dibersihkan |

---

## 5. Usulan Alur Demonstrasi (~10 Menit, Dapat Dipersingkat)

1. **0:00–1:30 — Input Pengguna Aktif**: Tunjukkan halaman `Temukan` (input ID 1–943, limit 5/10/20, footer menampilkan `λ` aktif). Jalankan **ID `1`** pada limit `10`.
2. **1:30–3:00 — Konsistensi Limit 5 / 10 / 20**: Ubah limit ke `5` dan `20`; tunjukkan 5 judul teratas identik dan seluruh `270` film yang pernah dinilai tetap tersaring.
3. **3:00–4:30 — Pergantian Pengguna & Penjelasan Skor**: Ganti ke **ID `42`** (*The Rock*), klik **`Kenapa film ini?`**, tunjukkan 3 kontributor positif terbesar + rincian jumlah bertanda, lalu tutup dengan `Esc`.
4. **4:30–6:00 — Fallback & Validasi Error**: Uji **ID `685`** (badge *Berdasarkan popularitas*, *Star Wars*, `501 pengguna`) dan **ID `9999`** (pesan error validasi + hasil lama bersih).
5. **6:00–7:30 — Tab Riwayat & Profil Selera**: Kembali ke **ID `1`**, buka `Riwayat` (filter positif = `161` film) dan `Profil Selera`.
6. **7:30–10:00 — Tab Evaluasi**: Jelaskan pemisahan 3 konteks: **Baseline Historis `λ = 100`** (`nDCG@10 = 0,3644`), **Nested CV 5×3** (`λ = 500`, `nDCG@10 = 0,3722`), dan **Seleksi Model Akhir** (`λ = 200`, `nDCG@10` validasi `0,3733`, bukan skor uji independen model 100% data), serta tunjukkan sub-tab `Multi-K`, `Nested CV & Tuning`, dan `Sensitivitas Threshold`.

## 6. Mode Offline, Cadangan, & Menghentikan Server

- Tanpa internet / cache TMDB, aplikasi menampilkan poster tipografi bawaan tanpa mengubah skor EASE.
- Jika API mati, footer menampilkan `Parameter model belum tersedia` (tidak menebak `λ = 100`).
- Tekan **`Ctrl + C`** pada kedua terminal setelah demonstrasi selesai.
