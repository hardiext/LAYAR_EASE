# GEMINI.md — Konvensi Proyek LAYAR

## Ringkasan Proyek
**LAYAR** adalah sistem rekomendasi film berbasis *model-based collaborative filtering* menggunakan metode **EASE** (Embarrassingly Shallow Autoencoders, Steck 2019) pada dataset **MovieLens 100K**, untuk tugas kelompok CLO 2. Repositori ini merupakan **reimplementasi** dari spesifikasi pada `LAYAR_MASTER_PROMPT.md` dan acuan akademik `Laporan_Layar_EASE.pdf` (kode asli `Layar_Source.zip` tidak tersedia di workspace).

## Konvensi Utama
- **Bahasa**: Bahasa Indonesia untuk UI, dokumentasi, dan laporan progres; bahasa Inggris untuk identifier kode.
- **Kejujuran data & hasil**: Tidak ada data contoh/palsu di UI, tidak ada hardcode per user ID, tidak ada angka acuan PDF yang disalin ke UI sebagai hasil aktual. Status reproduksi PDF (`MATCH`/`DIFF`) dilaporkan terpisah dari status fungsional lokal.
- **Keamanan & kebersihan repo**: Jangan commit `data/raw/`, `data/processed/`, `ml/artifacts/`, file rahasia `.env`, atau log lokal (`logs/`). Jangan memuat pickle dari sumber tak tepercaya (gunakan `.npz` + `manifest.json` dengan validasi hash dan dimensi).

## Metode & Spesifikasi ML (`ml/`)
- **Preprocessing MovieLens 100K**: Baca `u.data` (TSV tanpa header), `u.item` (delimiter `|`, Latin-1), dan `u.genre`. Hapus judul `unknown`. Gabungkan judul & tahun identik secara deterministik dengan ID acuan = `item_id` asli terkecil. Untuk rating ganda pengguna pada film yang sama, simpan timestamp terbaru; jika seri, simpan `item_id` asli terkecil.
- **Matriks interaksi**: `X` (`float64`, pengguna × film) bernilai 1 untuk rating 4–5, 0 untuk lainnya. `Seen` (boolean) menandai seluruh rating 1–5 agar film yang sudah dinilai (termasuk rating 1–3) tetap tersaring.
- **EASE**: `G = X.T @ X`, `P = np.linalg.solve(G + 100.0 * I, I)`, `B = -P / np.diag(P)[None, :]`, `diag(B) = 0`, `scores = X[u] @ B` dengan `lambda = 100.0`. Urutkan skor menurun, tie-break ID acuan menaik.
- **Penjelasan**: Kontribusi per film positif `i` terhadap kandidat `j` adalah `X[u, i] * B[i, j]`. Jumlah seluruh kontribusi bertanda = skor mentah hingga toleransi numerik. Tampilkan maksimal 3 kontribusi positif terbesar.
- **Fallback**: Pengguna valid tanpa rating positif (4–5) memakai **MostPopular** (jumlah pengguna unik dengan rating 4–5) sambil tetap menyaring `Seen[u]`.
- **Evaluasi 5-fold**: Seed 42, split terpisah untuk rating 4–5 dan 1–3 per pengguna lalu round-robin ke 5 fold. Bangun ulang `X`, `Seen`, `B`, dan popularitas hanya dari data latih tiap fold. Metrik: `Precision@10`, `Recall@10`, `nDCG@10`, `Hit Rate@10`, agregasi rata-rata 5 fold + simpangan baku sampel (`ddof=1`), serta analisis bucket riwayat positif latih (`0–19`, `20–49`, `50+`).

## Arsitektur
- `ml/` — Modul Python bersama untuk ETL, preprocessing, EASE, MostPopular, penjelasan, evaluasi 5-fold, ekspor artefak `.npz` + `manifest.json`, pengayaan metadata TMDB opsional (`ml/tmdb.py`), dan importer batch idempotent Supabase (`ml/supabase_sync.py`).
- `apps/api/` — FastAPI + Pydantic + Uvicorn (dikelola `uv`), memuat artefak sekali saat startup, mendukung mode eksplisit `LAYAR_DATA_MODE=local` (default) dan `LAYAR_DATA_MODE=supabase` (`apps/api/supabase_store.py`).
- `apps/web/` — Next.js App Router + TypeScript strict + Tailwind CSS + Motion + Lucide React + Recharts (dikelola `pnpm`) dengan 4 tampilan penuh: `Temukan`, `Riwayat`, `Profil Selera`, dan `Evaluasi`.
- `supabase/migrations/` — Skema SQL 9 tabel + indeks + RLS (`0001_init_layar.sql`).
- `hasil/` — Keluaran eksperimen (`per_fold.csv`, `per_pengguna.csv`, `ringkasan.json`, konfigurasi, grafik).
- `tests/` — Pengujian unit, anti-leakage, evaluator, API, dan integrasi TMDB/Supabase (`pytest`).
- `render.yaml` & `apps/web/vercel.json` — Konfigurasi deployment siap pakai (tidak dijalankan otomatis).

## Pengujian & Cara Melanjutkan
- Cek `TASKS.md` untuk mode aktif (`MODE INTI` / `MODE LANJUTAN` / `MODE AUDIT`), status tiap tahap (`A`–`F`), perintah aktual, dan bukti terakhir.
- Lanjutkan dari tahap paling awal yang belum berstatus `PASS` tanpa beralih mode secara otomatis.
