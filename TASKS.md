# TASKS.md — Status & Bukti Kerja LAYAR

- **Mode Aktif**: `MODE LANJUTAN` (Tahap A–F **SELESAI**)
- **Status Implementasi**: Reimplementasi penuh dari spesifikasi `LAYAR_MASTER_PROMPT.md` dan acuan `Laporan_Layar_EASE.pdf` (kode asli `Layar_Source.zip` tidak tersedia di workspace).
- **Status Reproduksi PDF**: **MATCH** (data pembersihan Δ=0 pada 12 indikator; 5-fold Δ=0 pada jumlah fold, positif uji, pengguna dievaluasi, metrik rata-rata 4 desimal, simpangan baku sampel, dan bucket panjang riwayat).

## Ringkasan Tahap (A–F)

| Tahap | Deskripsi | Status | Bukti Utama | Kendala / Batasan |
| --- | --- | --- | --- | --- |
| A | Audit repo & rencana perubahan | PASS | Dataset `data/raw/ml-100k/` & `Laporan_Layar_EASE.pdf` terverifikasi; `GEMINI.md`, `.gitignore`, `.env.example`, `pyproject.toml` dibuat. | Kode asli `Layar_Source.zip` & `.git` tidak tersedia; reimplementasi penuh. |
| B | Data & mesin rekomendasi EASE | PASS | `pytest tests/test_data_and_model.py` (5/5 PASS); `ml.train` ekspor `ml/artifacts/manifest.json` (`allow_pickle=False`); ID `1/42/685` & data = `MATCH`. | Python lokal `3.14.3` + `NumPy 2.3.5` (kompatibel Python `3.12`). |
| C | Evaluasi 5-fold yang dapat diaudit | PASS | `pytest tests/test_evaluation.py` (3/3 PASS); `ml.evaluate` ekspor `hasil/*` + 2 grafik PNG + `docs/reproduksi.md`; reproduksi PDF = `MATCH`. | Tidak ada. |
| D | Demo lokal utuh (API + Web Temukan & Evaluasi) | PASS | `pytest` (11/11), `ruff` (0 error), `tsc`/`eslint`/`vitest`/`next build` offline (PASS), Chrome `1440×900` & `390×844` (PASS, `docs/screenshots/01..09`). | Verifikasi browser menggunakan Chrome lokal via `playwright-core`. |
| E | Integrasi lanjutan (Supabase, TMDB, Riwayat, Profil Selera) | PASS | Migrasi SQL+RLS (`0001_init_layar.sql`) aktif di Supabase; `ml.supabase_sync` live upsert 9 tabel (`users: 943`, `genres: 19`, `movies: 1.663`, `movie_genres: 2.861`, `ratings: 99.684`, `movie_metadata: 80`, `model_versions: 1`, `evaluation_results: 1`, `fold_results: 5`); `ml.tmdb` live (`80` diproses → `72 verified`, `1 ambiguous`, `7 not_found`); uji paritas live `local` vs `supabase` untuk ID `1/42/685`, `9999` (404), dan evaluasi = `EXACT_MATCH`; `pytest` 15/15 PASS, `ruff` 0 error, `vitest` 3/3 PASS, Chrome `1440×900` & `390×844` PASS seluruh 4 tab (`docs/screenshots/01..12`), `render.yaml`, `apps/web/vercel.json`. | Deployment cloud Render/Vercel hanya disiapkan konfigurasi (tidak di-deploy otomatis tanpa izin eksplisit). |
| F | Penyerahan & uji ulang setup bersih | PASS | Uji setup dari nol di `%TEMP%\layar-clean-setup-check` (`uv venv`/`sync` → `ml.train` → `ml.evaluate` → `pytest` 15/15 → `pnpm install --frozen-lockfile` → `vitest` 3/3 → `next build`, exit 0, direktori sementara dibersihkan). `README.md` memisahkan perintah teruji Windows vs perintah disiapkan. | Tidak ada kendala pada alur lokal Windows. |

## Log Bukti Terbaru (Tahap E–F)

### Tahap E — Integrasi Lanjutan (`PASS` penuh termasuk TMDB & Supabase live)
- **Perintah nyata**:
  - `.venv\Scripts\python.exe -m ml.tmdb --limit 80` → **exit 0** (`newly_fetched: 80`, `verified: 72`, `ambiguous: 1`, `not_found: 7`)
  - `.venv\Scripts\python.exe -m ml.supabase_sync` → **exit 0** (`live_upsert`: `users: 943`, `genres: 19`, `movies: 1.663`, `movie_genres: 2.861`, `ratings: 99.684`, `movie_metadata: 80`, `model_versions: 1`, `evaluation_results: 1`, `fold_results: 5`)
  - Uji paritas live `create_app(data_mode="local")` vs `create_app(data_mode="supabase")` terhadap proyek Supabase aktif → **exit 0** (`LIVE_SUPABASE_PARITY=PASS`: `health`, `evaluation`, `evaluation/folds`, rekomendasi + skor + penjelasan + profil + riwayat + poster TMDB untuk ID `1`, `42`, `685`, dan `404` untuk ID `9999` seluruhnya `EXACT_MATCH`)
  - `.venv\Scripts\ruff.exe check ml apps/api tests` → **exit 0** (`All checks passed!`)
  - `.venv\Scripts\pytest.exe -q` → **exit 0** (**15 passed**)
  - `pnpm --dir apps/web run typecheck` → **exit 0**
  - `pnpm --dir apps/web run lint` → **exit 0**
  - `pnpm --dir apps/web run test` → **exit 0** (**3 passed** termasuk `Riwayat` filter & `Profil Selera`)
  - `pnpm --dir apps/web run build` → **exit 0** (offline production build)
  - `Set-Location apps\web; node scripts\verify-visual.mjs` → **exit 0** (seluruh 4 tab `Temukan`, `Riwayat`, `Profil Selera`, `Evaluasi` pada `1440×900` dan `390×844`, `scrollWidth == innerWidth`, 0 unexpected console errors)
- **Tangkapan layar tambahan (diinspeksi visual)**:
  - `docs/screenshots/10-desktop-riwayat.png`
  - `docs/screenshots/11-desktop-profil-selera.png`
  - `docs/screenshots/12-mobile-390-profil-selera.png`
  - `docs/screenshots/07-mobile-390-temukan.png` (diperbarui dengan navigasi 4 tab)

### Tahap F — Uji Setup Bersih & Penyerahan
- **Perintah nyata**: Eksekusi isolasi di `%TEMP%\layar-clean-setup-check` (hanya berkas sumber + `data/raw/ml-100k/`, tanpa `.venv`/`node_modules`/artefak):
  - `uv venv` + `uv sync --frozen --offline` → **exit 0**
  - `.venv\Scripts\python.exe -m ml.train` → **exit 0**
  - `.venv\Scripts\python.exe -m ml.evaluate` → **exit 0**
  - `.venv\Scripts\pytest.exe -q` → **exit 0** (`15 passed`)
  - `pnpm --dir apps/web install --frozen-lockfile` → **exit 0**
  - `pnpm --dir apps/web run test` → **exit 0** (`3 passed`)
  - `pnpm --dir apps/web run build` → **exit 0** (`CLEAN_SETUP_VERIFIED=PASS`)
- **URL lokal aktif**: Web `http://localhost:3000` · API `http://127.0.0.1:8000`

### Refinement UI V2 — Midnight Monochrome (`PASS`)
- **Catatan sumber**: `LAYAR_UI_REFINEMENT_V2.md` dan `layar-midnight.css` tidak ditemukan di root proyek, sehingga `apps/web/src/styles/layar-midnight.css` disusun langsung dari spesifikasi V2 dan referensi visual monokrom yang dilampirkan.
- **Perubahan utama**: Menghapus palet hijau/koral & font serif; menerapkan latar hitam pekat (`#080808`), pill navigasi putih aktif / charcoal nonaktif, tipografi sans-serif `Geist Sans`, poster portrait 2:3 autentik TMDB, koleksi film horizontal interaktif (`MovieShelf`) dengan 2 baris pada `limit=20`, hero backdrop redup, dan konsistensi monokrom pada `Temukan`, `Riwayat`, `Profil Selera`, `Evaluasi`, serta dialog penjelasan. Zero perubahan pada logika ML/EASE/evaluasi/Supabase/API.
- **Verifikasi nyata**:
  - `pnpm --dir apps/web run typecheck` · `lint` · `test` (**3/3 passed**) · `build` (offline) → **exit 0**
  - `.venv\Scripts\ruff.exe check ml apps/api tests` & `.venv\Scripts\pytest.exe -q` (**15/15 passed**) → **exit 0**
  - `Set-Location apps\web; node scripts\verify-visual.mjs` → **exit 0** (`1440×900` & `390×844`, `scrollWidth == innerWidth` pada 4 tab, 0 console error, 3 perbaikan visual diinspeksi ulang di `docs/screenshots/01..12` + `02b-desktop-user-1-limit20.png`).
