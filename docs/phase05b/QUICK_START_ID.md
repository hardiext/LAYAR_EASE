# Panduan Cepat Menjalankan Notebook Akademik LAYAR EASE (`QUICK_START_ID.md`)

Panduan ini menjelaskan cara menjalankan `LAYAR_EASE_Academic_Notebook.ipynb` di **Google Colab** maupun **Jupyter lokal**, skenario **offline**, serta urutan demonstrasi lisan **3 menit** di hadapan penguji.

---

## 1. Menjalankan di Google Colab (Dengan Internet)
1. Buka [Google Colab](https://colab.research.google.com/) → **File → Upload notebook** → pilih `LAYAR_EASE_Academic_Notebook.ipynb`.
2. Pastikan runtime memakai **Python 3 (CPU)** (tidak memerlukan GPU).
3. Pada sel **`CFG-01`**, biarkan bawaan:
   - `MODE = "DEMO"` (selesai ~15–25 detik)
   - `USER_ID = 1`, `K = 10`, `LAMBDA = 200.0` (mode demo direkomendasikan; ubah ke `100.0` untuk mode baseline API bawaan)
4. Klik **Runtime → Run all** (tidak ada *prompt* manual; sel `DATA-01` otomatis mengunduh MovieLens 100K dari GroupLens resmi).
5. *Catatan status*: Eksekusi lokal terverifikasi 100% deterministik; eksekusi pada sesi Google Colab daring berstatus **`UNVERIFIED`** hingga dijalankan pada akun Colab Anda sendiri.

## 2. Menjalankan di Jupyter Lokal (Termasuk Mode Offline)
### Prasyarat Dependensi
- Python `3.12+` dengan `numpy`, `pandas`, `scipy`, `matplotlib`, `certifi`, serta `jupyter` / `ipykernel`.
- Jika menjalankan di dalam repositori `LAYAR_EASE`:
```powershell
uv run --with jupyter --with pandas --with scipy --with matplotlib --with certifi jupyter lab docs/phase05b/LAYAR_EASE_Academic_Notebook.ipynb
```
### Fallback Offline (Tanpa Internet)
1. Pastikan berkas `u.data`, `u.item`, dan `u.genre` tersedia secara lokal (misal di `data/raw/ml-100k/`).
2. Setel variabel lingkungan (opsional jika tidak di root repo):
```powershell
$env:LAYAR_DATA_DIR = "data/raw/ml-100k"
```
3. Jalankan seluruh sel (`Run All`). Sel `DATA-01` mendeteksi ketiga berkas lokal dan langsung melewati pengunduhan jaringan (teruji dengan *proxy sinkhole* lokal: **PASS** dalam `17,16` detik).

## 3. Rute `FULL_CV` (Opsional — Evaluasi Lengkap 5-Fold Ber-Checkpoint)
Ubah `MODE = "FULL_CV"` pada sel **`CFG-01`** lalu jalankan ulang. Setiap fold luar yang selesai disimpan ke `layar_05b_checkpoints/fold_<f>.json` beserta sidik jari data+konfigurasi; *checkpoint* yang tidak cocok otomatis dibuang.

## 4. Urutan Demonstrasi Lisan 3 Menit (Untuk Sidang Penguji)
- **Menit 0:00–0:45 — Tunjukkan Ciri Inti EASE (`EASE-01` & `SYN-01`)**:
  - Arahkan langsung ke jangkar **`EASE-01`**, baris `# E05` (`A = G + lam * I`), `# E06` (`P = np.linalg.solve(A, I)`), `# E08` (`B = -P / d[None, :]`), dan `# E09` (`np.fill_diagonal(B, 0.0)`).
  - Tunjukkan **`SYN-01`**: bukti 4×3 cocok persis dengan regresi *ridge* per kolom (galat `1,11e-16`), dan bug normalisasi baris tertangkap assertion pada galat `0,2273`.
- **Menit 0:45–1:45 — Telusur Pengguna Nyata (`MAP-01`, `SCORE-01`, `EXPL-01`)**:
  - Jelaskan mengapa pemetaan eksplisit `item_to_idx` wajib dipakai (`17` celah ID non-kontigu; `id - 1` gagal).
  - Tunjukkan Pengguna #1 (`Schindler's List`: `0,5670` di `λ = 200` vs `0,4767` di `λ = 100`), Pengguna #42 (`The Rock`: jumlah 68 kontribusi positif + 47 negatif = skor mentah eksak `0,6849`, galat `0,0`), dan fallback Pengguna #685 (`Star Wars`, 501 penyuka).
- **Menit 1:45–3:00 — Evaluasi Jujur & Aplikasi Web Resmi (`SPLIT-01`, `COMP-01`, `PLOT-01`)**:
  - Tunjukkan Fold 1 Pengguna #1 (`33` positif uji, `6` hit pada posisi `[1, 2, 4, 7, 8, 10]`, `nDCG@10 = 0,6602`), grafik perbandingan EASE vs Item-KNN vs MostPopular yang baru dihitung, serta pemisahan 3 konteks model (`λ=100`, `λ=500`, `λ=200`).
  - Tutup dengan menunjukkan antarmuka web resmi LAYAR (`http://localhost:3000`) sebagai UI produksi.
