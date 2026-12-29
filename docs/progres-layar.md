# Progres Eksekusi LAYAR EASE

Dokumen ini mencatat hasil verifikasi aktual, perubahan terarah, dan langkah pemulihan aman pada setiap fase panduan `LAYAR_Antigravity.md`.

---

## Fase 01 — Reproduksi, Audit, dan Perbaikan Wajib

- **Tanggal Verifikasi**: 29 Desember 2026
- **Branch Kerja Lokal**: `cholid/layar-review`
- **Commit Dasar (`origin/main`)**: `75f5b169e22f33bc4c2acf6cb5826ca26128ec87` (`75f5b16 layar`, selisih `0/0` terhadap `origin/main`)
- **Lingkungan Aktual**:
  - Python `3.12.10` (`NumPy 2.3.5`)
  - `uv 0.13.12`
  - Node.js `v24.22.0`
  - `pnpm 12.31.0` (via `corepack pnpm`)
  - Browser uji visual: Google Chrome headless via `playwright-core`
  - Mode data: `LAYAR_DATA_MODE=local` (tidak ada penulisan ke Supabase aktif, tidak ada push/deploy)

### Ringkasan Temuan & Perbaikan Fase 01

1. **Perbaikan SSL unduh MovieLens 100K (`ml/data.py`)**: `urllib.request.urlretrieve` gagal pada Python 3.12 Windows bersih dengan `SSL: CERTIFICATE_VERIFY_FAILED`. Diperbaiki secara aman menggunakan `urllib.request.urlopen` dengan `ssl.create_default_context(cafile=certifi.where())` (bila `certifi` tersedia, tanpa mematikan verifikasi sertifikat). Unduhan berhasil dengan SHA-256 `u.data`, `u.item`, `u.genre` identik dengan `hasil/ringkasan.json`.
2. **Dukungan direktori tangkapan layar opsional (`apps/web/scripts/verify-visual.mjs`)**: Menambahkan dukungan opsional `LAYAR_SCREENSHOT_DIR` (default tetap `../../docs/screenshots`) agar uji visual lokal tanpa TMDB dapat diverifikasi dengan tangkapan layar aktual tanpa menimpa tangkapan layar tim di `docs/screenshots/`.
3. **Reproduksi Baseline 5-Fold (`ml.train` & `ml.evaluate`)**:
   - Salinan `hasil/` disimpan sementara di `%TEMP%\layar-hasil-backup` sebelum eksekusi.
   - Seluruh angka pembersihan (`99.684` interaksi, `943` pengguna, `1.663` film, `55.198` positif) dan metrik 5-fold (`EASE`: `0,2572 / 0,2840 / 0,3644 / 0,8627`; `MostPopular`: `0,1344 / 0,1253 / 0,1759 / 0,6288`) cocok dengan selisih mentah `0.0` terhadap salinan `hasil/` sebelumnya (`per_fold.csv` dan `per_pengguna.csv` identik byte-per-byte) serta `MATCH` 4 desimal terhadap `Laporan_Layar_EASE.pdf`.
   - Berkas `hasil/` dipulihkan dari salinan cadangan agar tidak menimbulkan perubahan *timestamp* yang tidak perlu pada artefak tim.
4. **Verifikasi Runtime API & Web**:
   - Pengujian langsung ke `http://127.0.0.1:8000` untuk ID `1`, `42`, `685`, dan `9999` pada `limit = 5, 10, 20`: unik, terurut menurun (tie-break ID menaik), nol irisan dengan `Seen`, konsistensi awalan 5/10/20, penjelasan ID `42` (`A Time to Kill`, `+0,0750`, jumlah kontribusi bertanda = skor mentah), fallback popularitas ID `685` (`Star Wars`, `501` pengguna), dan `404` untuk ID `9999` → **PASS**.
   - `verify-visual.mjs` pada desktop `1440×900` dan ponsel `390×844` (termasuk tampilan tanpa poster tipografi bawaan, 4 tab, dialog keyboard `Esc`, dan pembersihan hasil lama saat ID salah) → **PASS** (`0` overflow horizontal, `0` unexpected console error).
5. **Dokumen Laporan & Pembaruan README**:
   - Menyusun `docs/laporan-layar.md` (status `DRAF` menunggu nomor kelompok & anggota 02–dst) dan `docs/Laporan_LAYAR_Revisi.pdf` dengan mempertahankan `Laporan_Layar_EASE.pdf` tetap utuh.
   - Memperbarui `README.md` agar tidak merujuk path lokal lama `D:\web3\Layar` serta mencantumkan catatan `corepack pnpm` dan `uv sync --frozen`.

### Perintah Pemulihan Aman (Tanpa `git reset --hard` / `git clean`)

- Melihat perubahan kerja saat ini:
  ```powershell
  git status --short --branch
  git diff --stat
  ```
- Mengembalikan satu berkas tertentu ke kondisi commit dasar bila diperlukan:
  ```powershell
  git checkout -- <path-berkas>
  ```
- Kembali ke branch `main` tanpa menghapus branch `cholid/layar-review`:
  ```powershell
  git checkout main
  ```
- Mengulang pembangunan artefak lokal & uji otomatis dari awal (mode lokal):
  ```powershell
  $env:LAYAR_DATA_MODE = "local"
  uv run --frozen python -m ml.train
  uv run --frozen pytest -q
  uv run --frozen ruff check ml apps/api tests
  corepack pnpm --dir apps/web run typecheck
  corepack pnpm --dir apps/web run lint
  corepack pnpm --dir apps/web run test
  corepack pnpm --dir apps/web run build
  ```

---

## Fase 02 — Evaluasi Multi-K (`K = 5, 10, 20`) & Pembanding Terpersonalisasi (`Item-KNN`)

- **Tanggal Verifikasi**: 29 Desember 2026
- **Branch Kerja Lokal**: `cholid/layar-review`
- **Commit Checkpoint Fase 01**: `5720eb3` (di atas commit dasar `75f5b169e22f33bc4c2acf6cb5826ca26128ec87`)
- **Perubahan Terarah**:
  - Menambahkan `certifi>=2024.0.0` sebagai dependensi langsung di `pyproject.toml` + `uv.lock` (karena `ml/data.py` mengimpor `certifi` langsung).
  - Menambahkan modul pembanding `ml/item_knn.py` (Item-KNN *cosine similarity* pada `X` biner positif, `float64`, diagonal nol, `neighbor_count = 40` ditetapkan sebelum melihat hasil, tie-break ID kanonik menaik, fallback `MostPopular` pada *cold-start*).
  - Menambahkan runner terpisah `ml/experiments.py` yang mengekspor seluruh keluaran Fase 02 ke `hasil/eksperimen/phase02/` (8 berkas JSON/CSV + 5 grafik PNG) tanpa mengubah `ml/evaluate.py` maupun berkas `hasil/` lama.
  - Menambahkan pengujian otomatis `tests/test_item_knn.py` dan `tests/test_experiments.py` (total `22` tes Python).
  - Menyusun laporan akademik eksperimen di `docs/eksperimen-phase02.md` (PDF revisi tetap berstatus `DRAF`).
- **Hasil Verifikasi Nyata**:
  - `uv run --frozen python -m ml.experiments` → **PASS** (`~20` detik total; `36` kombinasi agregat, `180` nilai fold, `28.224` uji awalan, `28.224` uji monotonisitas, hash 5-fold `b88eb63307f1bf7f9b18994b874821b36b1788103d5c9b8c5685207b5fd6359b`).
  - Regresi baseline Top-10 (`baseline_regression.json`) → **PASS** (selisih `0,0` presisi penuh terhadap `hasil/ringkasan.json` untuk EASE dan MostPopular).
  - `uv run --frozen pytest -q` → **PASS** (`22 passed`).
  - `uv run --frozen ruff check ml apps/api tests` → **PASS** (`0 error`).
  - Berkas `hasil/` lama (`per_fold.csv`, `per_pengguna.csv`, `ringkasan.json`, `konfigurasi_eksperimen.json`, dan 2 grafik lama) terverifikasi **tidak berubah**.

### Perintah Pemulihan Aman Fase 02

- Kembali ke checkpoint Fase 01 tanpa kehilangan riwayat lokal:
  ```powershell
  git status --short --branch
  git diff --stat
  ```
- Mengulang eksperimen Fase 02 secara terisolasi:
  ```powershell
  $env:LAYAR_DATA_MODE = "local"
  $env:OMP_NUM_THREADS = "4"
  $env:OPENBLAS_NUM_THREADS = "4"
  uv run --frozen python -m ml.experiments
  uv run --frozen pytest -q
  uv run --frozen ruff check ml apps/api tests
  ```

---

## Fase 03 — Nested Cross-Validation, Optimisasi Hiperparameter, & Sensitivitas Ambang

- **Tanggal Verifikasi**: 29 Desember 2026
- **Branch Kerja Lokal**: `cholid/layar-review`
- **Commit Checkpoint Fase 02**: `5c557d3` (di atas Fase 01 `5720eb3` dan dasar `75f5b169e22f33bc4c2acf6cb5826ca26128ec87`)
- **Perubahan Terarah**:
  - Menambahkan `ml/tuning.py` (Eksperimen A: 5×3 Nested CV EASE `λ ∈ [10, 50, 100, 200, 500, 1000]`; Eksperimen B: 5×3 Nested CV Item-KNN `N ∈ [10, 20, 40, 60, 80, 100]`; Eksperimen C: perbandingan 5 konfigurasi pada `K = 5, 10, 20`; Eksperimen D: sensitivitas ambang `rating ≥ 3, 4, 5` dengan Analisis A & B; checkpoint per fold luar + resume aman).
  - Menambahkan `tests/test_tuning.py` (5 kelompok pengujian termasuk uji mutasi rating `outer_test` untuk anti-kebocoran).
  - Menyusun `docs/eksperimen-phase03.md` dan mengekspor 16 berkas JSON/CSV + 6 grafik PNG ke `hasil/eksperimen/phase03/`.
- **Hasil Verifikasi Nyata**:
  - `uv run --frozen python -m ml.tuning` → **PASS** (`291,06s` total; `90` evaluasi internal EASE, `90` evaluasi internal Item-KNN, `60` agregat & `300` nilai fold luar; `λ = 500` terpilih di 5/5 fold, `N = 100` terpilih di 5/5 fold).
  - Regresi baseline (`baseline_regression.json`) → **PASS** (`delta = 0,0` presisi penuh terhadap Fase 02 untuk `EASE Tetap`, `Item-KNN Tetap`, dan `MostPopular`).
  - `uv run --frozen pytest -q` → **PASS** (`27 passed`).
  - `uv run --frozen ruff check ml apps/api tests` → **PASS** (`0 error`).
  - Model demo produksi (`λ = 100`), `hasil/` lama, `hasil/eksperimen/phase02/`, dan `docs/Laporan_LAYAR_Revisi.pdf` (`DRAF`) dipertahankan utuh.
