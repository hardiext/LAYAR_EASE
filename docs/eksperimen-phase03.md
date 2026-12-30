# Eksperimen Fase 03 — Validasi Silang Bersarang (*Nested CV*), Optimisasi Hiperparameter, dan Analisis Sensitivitas Ambang Rating

Dokumen ini mencatat hasil aktual eksperimen Fase 03 LAYAR pada dataset MovieLens 100K. Seluruh angka berasal langsung dari eksekusi [ml/tuning.py](../ml/tuning.py) yang tersimpan di `hasil/eksperimen/phase03/`. Implementasi baseline, artefak Fase 01 (`hasil/`), artefak Fase 02 (`hasil/eksperimen/phase02/`), serta konfigurasi model demo produksi (`λ = 100`) dipertahankan utuh tanpa perubahan.

> **Keterbukaan metodologis**: Hasil 5 fold luar pada konfigurasi tetap (`λ = 100`, `N = 40`, `MostPopular`) sudah pernah diamati tim pada Fase 01 dan Fase 02. Oleh karena itu, eksperimen ini **bukan** uji eksternal independen yang belum pernah dilihat sama sekali, melainkan evaluasi bersarang terkontrol pada partisi acak yang dibekukan. Laporan ini juga **tidak mengklaim signifikansi statistik formal** karena belum dilakukan uji hipotesis berpasangan.

---

## 1. Tujuan & Pertanyaan Penelitian

Fase 03 menjawab lima pertanyaan penelitian melalui eksperimen nyata:

- **RQ1**: Bagaimana parameter regularisasi `λ` memengaruhi kinerja rekomendasi EASE?
- **RQ2**: Bagaimana ukuran ketetanggaan `N` memengaruhi kinerja rekomendasi Item-KNN (*cosine*)?
- **RQ3**: Apakah EASE hasil penyetelan (*tuned*) mengungguli EASE tetap (`λ = 100`), Item-KNN hasil penyetelan, dan MostPopular di bawah protokol evaluasi luar yang identik?
- **RQ4**: Bagaimana ambang rating positif (`≥ 3`, `≥ 4`, `≥ 5`) memengaruhi metrik rekomendasi serta cakupan populasi pengguna?
- **RQ5**: Seberapa stabil hiperparameter terpilih di seluruh 5 fold luar?

---

## 2. Dataset & Protokol Evaluasi Bersarang (*Nested Cross-Validation*)

- **Dataset**: MovieLens 100K bersih (`99.684` interaksi dari `100.000` mentah, `943` pengguna, `1.663` film kanonik, `55.198` positif pada ambang acuan `≥ 4`).
- **5 Fold Luar Beku**: Menggunakan keanggotaan fold yang identik dengan Fase 01 dan Fase 02 (`seed = 42`, SHA-256 gabungan terverifikasi: `b88eb63307f1bf7f9b18994b874821b36b1788103d5c9b8c5685207b5fd6359b`).
- **3 Fold Internal per Fold Luar (`5 × 3` Nested CV)**: Pada setiap fold luar `f ∈ {1..5}`, hanya `outer_train` (`~79.747` interaksi) yang dibagi secara deterministik menjadi 3 fold internal (`seed = 42 + f`, stratifikasi rating `4–5` vs `1–3` per pengguna). Data `outer_test` tidak pernah masuk ke pembagian internal maupun proses pemilihan hiperparameter.
- **Mengapa data uji luar tidak boleh dipakai memilih hiperparameter**: Memilih `λ` atau `N` berdasarkan skor `outer_test` menimbulkan bias seleksi (*optimistic bias* / kebocoran evaluasi) sehingga skor uji tidak lagi mencerminkan generalisasi. *Nested CV* memisahkan sepenuhnya pemilihan model (fold internal) dari pengukuran kinerja akhir (fold luar).
- **Metrik seleksi utama**: Rata-rata `nDCG@10` internal tertinggi (dipilih sebelum eksperimen karena peka terhadap urutan peringkat teratas). Jika dua kandidat seri dalam toleransi `1e-12`, dipilih nilai hiperparameter yang lebih kecil.

### Teori & Rasional Kandidat Hiperparameter

- **EASE (`λ ∈ [10, 50, 100, 200, 500, 1000]`)**: Pada optimisasi $\min_B \|X - XB\|_F^2 + \lambda \|B\|_F^2$ dengan $\operatorname{diag}(B) = 0$ (Steck 2019), `λ` mengendalikan tingkat penyusutan bobot terhadap matriks Gram $G = X^\top X$. Rentang kandidat `10` hingga `1000` dipilih untuk mengamati sensitivitas kinerja validasi internal dari regularisasi rendah hingga tinggi; di antara kandidat yang diuji pada validasi internal 3-fold, `λ = 500` memperoleh rata-rata `nDCG@10` tertinggi (`0,2817`), sedangkan nilai di bawah maupun di atasnya menghasilkan skor validasi internal yang lebih rendah (kurva validasi saja tidak cukup untuk mengklaim *overfitting* atau *underfitting* secara definitif).
- **Item-KNN Cosine (`N ∈ [10, 20, 40, 60, 80, 100]`)**: `N` membatasi jumlah tetangga positif teratas per film target. `N` terlalu kecil (`10`) memangkas banyak sinyal relevan pada katalog `1.663` film (*under-coverage*), sedangkan `N` lebih besar mengumpulkan lebih banyak bukti kemiripan positif (dengan risiko derau bila terlalu besar).

---

## 3. Pencegahan Kebocoran Data (*Leakage Prevention*)

Seluruh pemeriksaan pada `hasil/eksperimen/phase03/leakage_validation.json` berstatus **PASS**:
1. `outer_train` dan `outer_test` saling lepas; `inner_train` dan `inner_val` saling lepas; seluruh interaksi internal adalah himpunan bagian ketat dari `outer_train`.
2. `X`, `Seen`, `B` (EASE), `S`/`W` (Item-KNN), dan `MostPopular` selalu dibangun hanya dari subset latih masing-masing (internal saat seleksi, latih luar penuh saat uji luar).
3. **Uji mutasi rating uji luar (`tests/test_tuning.py`)**: Mengubah seluruh nilai rating pada `outer_test` (`≥4 ↔ 1/5`) sambil mempertahankan keanggotaan fold beku terbukti menghasilkan `selected_lambda`, `selected_neighbors`, hash fold internal, dan seluruh skor `nDCG@10` internal yang **100% identik**.

---

## 4. Hasil Eksperimen A & B — Validasi Internal & Stabilitas Hiperparameter

### Rata-rata Validasi Internal 3-Fold (`nDCG@10`, Bukan Data Uji Luar)

| EASE `λ` | Rata-rata nDCG@10 Internal (±SD antar 5 fold luar) | Item-KNN `N` | Rata-rata nDCG@10 Internal (±SD antar 5 fold luar) |
| ---: | ---: | ---: | ---: |
| 10 | 0,2225 (±0,0038) | 10 | 0,2047 (±0,0021) |
| 50 | 0,2544 (±0,0051) | 20 | 0,2198 (±0,0038) |
| 100 | 0,2676 (±0,0043) | 40 | 0,2362 (±0,0036) |
| 200 | 0,2768 (±0,0034) | 60 | 0,2446 (±0,0056) |
| **500** | **0,2817 (±0,0031)** | 80 | 0,2501 (±0,0050) |
| 1000 | 0,2758 (±0,0029) | **100** | **0,2518 (±0,0055)** |

![Kurva Validasi Internal EASE](../hasil/eksperimen/phase03/ease_lambda_validation.png)

![Kurva Validasi Internal Item-KNN](../hasil/eksperimen/phase03/itemknn_neighbor_validation.png)

### Parameter Terpilih per Fold Luar (`hasil/eksperimen/phase03/selected_parameters.csv`)

| Fold Luar | Inner Seed | `λ` EASE Terpilih | nDCG@10 Internal (EASE) | nDCG@10 Uji Luar (EASE Tuned vs Tetap) | `N` Item-KNN Terpilih | nDCG@10 Internal (KNN) | nDCG@10 Uji Luar (KNN Tuned vs Tetap) |
| :---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: |
| 1 | 43 | **500** | 0,2870 | 0,3774 vs 0,3683 | **100** | 0,2612 | 0,3376 vs 0,3240 |
| 2 | 44 | **500** | 0,2818 | 0,3683 vs 0,3597 | **100** | 0,2513 | 0,3385 vs 0,3301 |
| 3 | 45 | **500** | 0,2804 | 0,3649 vs 0,3636 | **100** | 0,2507 | 0,3315 vs 0,3195 |
| 4 | 46 | **500** | 0,2810 | 0,3769 vs 0,3630 | **100** | 0,2488 | 0,3391 vs 0,3212 |
| 5 | 47 | **500** | 0,2785 | 0,3736 vs 0,3673 | **100** | 0,2471 | 0,3374 vs 0,3201 |

- **Stabilitas parameter (RQ5)**: Kedua metode menunjukkan rasio konsistensi **`1,00` (5 dari 5 fold luar)**: EASE selalu memilih `λ = 500` (puncak interior yang jelas di antara `200` dan `1000`), sedangkan Item-KNN selalu memilih `N = 100` (batas atas grid kandidat, dengan kenaikan yang mulai melandai dari `N = 80` ke `100`).

![Stabilitas Pemilihan Hiperparameter per Fold Luar](../hasil/eksperimen/phase03/selected_parameters_per_fold.png)

---

## 5. Hasil Eksperimen C — Perbandingan 5 Konfigurasi pada Data Uji Luar (`K = 5, 10, 20`)

*60 kombinasi agregat (5 konfigurasi × 3 K × 4 metrik) dan 300 nilai fold luar terverifikasi lengkap. Rata-rata 5 fold ± simpangan baku sampel (`ddof = 1`).*

| K | Konfigurasi | Precision@K (±SD) | Recall@K (±SD) | nDCG@K (±SD) | Hit Rate@K (±SD) |
| :---: | --- | ---: | ---: | ---: | ---: |
| **5** | MostPopular | 0,1595 (±0,0025) | 0,0725 (±0,0019) | 0,1814 (±0,0043) | 0,4904 (±0,0110) |
| **5** | Item-KNN Tetap (N=40) | 0,2897 (±0,0045) | 0,1605 (±0,0044) | 0,3296 (±0,0065) | 0,7128 (±0,0109) |
| **5** | Item-KNN Tuned (N=100) | 0,3015 (±0,0009) | 0,1724 (±0,0050) | 0,3455 (±0,0032) | 0,7319 (±0,0140) |
| **5** | EASE Tetap (λ=100) | 0,3210 (±0,0036) | 0,1895 (±0,0039) | 0,3732 (±0,0035) | 0,7728 (±0,0114) |
| **5** | **EASE Tuned (λ=500)** | **0,3295 (±0,0017)** | **0,1929 (±0,0040)** | **0,3828 (±0,0036)** | **0,7738 (±0,0046)** |
| **10** | MostPopular | 0,1344 (±0,0033) | 0,1253 (±0,0039) | 0,1759 (±0,0043) | 0,6288 (±0,0103) |
| **10** | Item-KNN Tetap (N=40) | 0,2362 (±0,0035) | 0,2518 (±0,0050) | 0,3230 (±0,0043) | 0,8270 (±0,0087) |
| **10** | Item-KNN Tuned (N=100) | 0,2426 (±0,0039) | 0,2618 (±0,0047) | 0,3368 (±0,0030) | 0,8406 (±0,0092) |
| **10** | EASE Tetap (λ=100) | 0,2572 (±0,0031) | 0,2840 (±0,0061) | 0,3644 (±0,0035) | 0,8627 (±0,0104) |
| **10** | **EASE Tuned (λ=500)** | **0,2625 (±0,0022)** | **0,2885 (±0,0084)** | **0,3722 (±0,0054)** | **0,8710 (±0,0070)** |
| **20** | MostPopular | 0,1125 (±0,0024) | 0,2039 (±0,0055) | 0,1890 (±0,0046) | 0,7528 (±0,0102) |
| **20** | Item-KNN Tetap (N=40) | 0,1821 (±0,0018) | 0,3704 (±0,0035) | 0,3385 (±0,0030) | 0,9107 (±0,0104) |
| **20** | Item-KNN Tuned (N=100) | 0,1835 (±0,0017) | 0,3781 (±0,0067) | 0,3501 (±0,0027) | 0,9118 (±0,0120) |
| **20** | EASE Tetap (λ=100) | 0,1935 (±0,0010) | 0,3983 (±0,0049) | 0,3764 (±0,0035) | 0,9281 (±0,0063) |
| **20** | **EASE Tuned (λ=500)** | **0,1965 (±0,0020)** | **0,4043 (±0,0078)** | **0,3831 (±0,0058)** | **0,9320 (±0,0090)** |

![Perbandingan 5 Konfigurasi pada Data Uji Luar Top-10](../hasil/eksperimen/phase03/fixed_vs_tuned_comparison.png)

- **Jawaban RQ3**: Pada protokol uji luar yang identik, **EASE Tuned (`λ = 500`)** memperoleh skor tertinggi di seluruh `K = 5, 10, 20` dan seluruh 4 metrik:
  - Dibanding **EASE Tetap (`λ = 100`)** pada Top-10: `Precision@10` `+0,0053` (`+2,06%`), `Recall@10` `+0,0046` (`+1,60%`), `nDCG@10` `+0,0078` (`+2,15%`), `Hit Rate@10` `+0,0083` (`+0,96%`).
  - Dibanding **Item-KNN Tuned (`N = 100`)** pada Top-10: `nDCG@10` unggul `+0,0354` (`+10,51%` relatif).
  - **Catatan model demo produksi**: Model demo lokal pada aplikasi web (`ml/train.py`, `ml/artifacts/`) **tetap dipertahankan pada `λ = 100`** sesuai kontrak Fase 01–03 dan tidak diubah otomatis.

---

## 6. Hasil Eksperimen D — Sensitivitas Ambang Rating Positif (`≥ 3`, `≥ 4`, `≥ 5`)

Keanggotaan 5 fold luar **tidak berubah**; hanya definisi positif (`X_train` dan label relevansi uji) yang disesuaikan per ambang, sementara masker `Seen` tetap menyaring seluruh rating `1–5`.

### Analisis A — Seluruh Pengguna Layak per Ambang (`threshold_sensitivity.csv`, Top-10)

| Ambang | Positif Total (Kepadatan) | Rata-rata Pengguna/Fold (Total Pasangan / Dikecualikan / Fallback) | Algoritma | Precision@10 (±SD) | Recall@10 (±SD) | nDCG@10 (±SD) | Hit Rate@10 (±SD) |
| :---: | :---: | :---: | --- | ---: | ---: | ---: | ---: |
| **≥ 3** | 82.264 (5,25%) | 942,6 (4.713 / 2 / 0) | MostPopular | 0,1717 (±0,0041) | 0,1211 (±0,0029) | 0,2030 (±0,0042) | 0,7386 (±0,0093) |
| **≥ 3** | 82.264 (5,25%) | 942,6 (4.713 / 2 / 0) | Item-KNN (N=40) | 0,2989 (±0,0037) | 0,2237 (±0,0037) | 0,3650 (±0,0020) | 0,8841 (±0,0110) |
| **≥ 3** | 82.264 (5,25%) | 942,6 (4.713 / 2 / 0) | **EASE (λ=100)** | **0,3271 (±0,0035)** | **0,2552 (±0,0035)** | **0,4131 (±0,0032)** | **0,9153 (±0,0038)** |
| **≥ 4** | 55.198 (3,52%) | 940,8 (4.704 / 11 / 0) | MostPopular | 0,1344 (±0,0033) | 0,1253 (±0,0039) | 0,1759 (±0,0043) | 0,6288 (±0,0103) |
| **≥ 4** | 55.198 (3,52%) | 940,8 (4.704 / 11 / 0) | Item-KNN (N=40) | 0,2362 (±0,0035) | 0,2518 (±0,0050) | 0,3230 (±0,0043) | 0,8270 (±0,0087) |
| **≥ 4** | 55.198 (3,52%) | 940,8 (4.704 / 11 / 0) | **EASE (λ=100)** | **0,2572 (±0,0031)** | **0,2840 (±0,0061)** | **0,3644 (±0,0035)** | **0,8627 (±0,0104)** |
| **≥ 5** | 21.140 (1,35%) | 809,8 (4.049 / 666 / 39) | MostPopular | 0,0844 (±0,0042) | 0,1673 (±0,0134) | 0,1517 (±0,0106) | 0,4853 (±0,0168) |
| **≥ 5** | 21.140 (1,35%) | 809,8 (4.049 / 666 / 39) | Item-KNN (N=40) | 0,1195 (±0,0054) | 0,2342 (±0,0144) | 0,2200 (±0,0118) | 0,5817 (±0,0170) |
| **≥ 5** | 21.140 (1,35%) | 809,8 (4.049 / 666 / 39) | **EASE (λ=100)** | **0,1364 (±0,0053)** | **0,2867 (±0,0127)** | **0,2644 (±0,0131)** | **0,6622 (±0,0158)** |

### Analisis B — Irisan Pengguna Layak di Ketiga Ambang (`threshold_common_users.csv`, `809,8` pengguna/fold = `4.049` pasangan)

| Ambang | Algoritma | Precision@10 (±SD) | Recall@10 (±SD) | nDCG@10 (±SD) | Hit Rate@10 (±SD) |
| :---: | --- | ---: | ---: | ---: | ---: |
| **≥ 3** | MostPopular | 0,1857 (±0,0052) | 0,1179 (±0,0047) | 0,2161 (±0,0052) | 0,7682 (±0,0139) |
| **≥ 3** | Item-KNN (N=40) | 0,3187 (±0,0051) | 0,2120 (±0,0016) | 0,3788 (±0,0017) | 0,9000 (±0,0070) |
| **≥ 3** | **EASE (λ=100)** | **0,3472 (±0,0049)** | **0,2403 (±0,0036)** | **0,4241 (±0,0033)** | **0,9254 (±0,0043)** |
| **≥ 4** | MostPopular | 0,1493 (±0,0043) | 0,1273 (±0,0035) | 0,1909 (±0,0058) | 0,6777 (±0,0117) |
| **≥ 4** | Item-KNN (N=40) | 0,2573 (±0,0042) | 0,2407 (±0,0031) | 0,3361 (±0,0042) | 0,8570 (±0,0092) |
| **≥ 4** | **EASE (λ=100)** | **0,2798 (±0,0042)** | **0,2718 (±0,0058)** | **0,3781 (±0,0042)** | **0,8865 (±0,0114)** |
| **≥ 5** | MostPopular | 0,0844 (±0,0042) | 0,1673 (±0,0134) | 0,1517 (±0,0106) | 0,4853 (±0,0168) |
| **≥ 5** | Item-KNN (N=40) | 0,1195 (±0,0054) | 0,2342 (±0,0144) | 0,2200 (±0,0118) | 0,5817 (±0,0170) |
| **≥ 5** | **EASE (λ=100)** | **0,1364 (±0,0053)** | **0,2867 (±0,0127)** | **0,2644 (±0,0131)** | **0,6622 (±0,0158)** |

![Sensitivitas Ambang Rating Positif](../hasil/eksperimen/phase03/threshold_sensitivity.png)

![Dampak Ambang Rating terhadap Kepadatan Positif dan Cakupan Pengguna](../hasil/eksperimen/phase03/threshold_user_coverage.png)

- **Mengapa ambang dengan skor tertinggi tidak boleh dipilih otomatis**: Ambang rating menentukan **definisi relevansi** (*learning objective*), bukan sekadar hiperparameter. Pada `rating ≥ 3` (`82.264` positif), banyak film bernilai netral dianggap relevan sehingga `Precision@10` dan `nDCG@10` secara mekanis lebih tinggi, tetapi tidak lagi mencerminkan rekomendasi film yang benar-benar disukai. Sebaliknya, pada `rating ≥ 5` (`21.140` positif), `666` pasangan pengguna–fold tersisih dari evaluasi dan `39` pasangan jatuh ke fallback popularitas. Ambang `rating ≥ 4` menjaga keseimbangan antara makna "disukai" dan cakupan populasi (`99,77%` pasangan tetap dievaluasi).

---

## 7. Biaya Komputasi, Keterbatasan, & Reproduksi

- **Waktu eksekusi terukur (`runtime_summary.json`)**: Total `291,06 detik` (`4 menit 51 detik`) pada AMD Ryzen 5 5600U (4 thread BLAS), terdiri dari ~`39–49s` validasi internal, ~`4,1–4,8s` evaluasi luar, dan ~`9,7–13,0s` sensitivitas ambang per fold luar. Checkpoint per fold tersimpan di `hasil/eksperimen/phase03/checkpoints/` untuk mendukung resume aman.
- **Keterbatasan**: (1) `N = 100` pada Item-KNN berada di batas atas grid kandidat; (2) perbandingan bersifat deskriptif tanpa uji signifikansi statistik formal; (3) partisi 5-fold acak belum mengukur skenario temporal (*chronological split*).
- **Perintah reproduksi (Windows PowerShell)**:

```powershell
$env:LAYAR_DATA_MODE = "local"
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"

uv run --frozen python -m ml.tuning
uv run --frozen pytest -q
uv run --frozen ruff check ml apps/api tests
```

### Referensi Akademik Terverifikasi
1. Steck, H. (2019). Embarrassingly shallow autoencoders for sparse data. *WWW '19*, 3251–3257. https://doi.org/10.1145/3308558.3313710
2. Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM TiiS*, 5(4), Article 19. https://doi.org/10.1145/2827872
