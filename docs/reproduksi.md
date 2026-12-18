# Laporan Reproduksi Eksperimen LAYAR

Dokumen ini mencatat hasil verifikasi dan perbandingan antara **reimplementasi** LAYAR (karena kode asli `Layar_Source.zip` tidak tersedia di workspace) terhadap angka acuan pada `Laporan_Layar_EASE.pdf`.

- **Status Reproduksi Data**: `MATCH` (selisih = 0 pada seluruh 12 indikator pembersihan & distribusi rating)
- **Status Reproduksi Evaluasi 5-Fold**: `MATCH` (selisih = 0 pada seluruh ukuran fold, jumlah positif uji, jumlah pengguna dievaluasi, serta rata-rata & simpangan baku metrik hingga 4 desimal)
- **Lingkungan Pengujian**: Windows, Python 3.14.3 (kompatibel Python 3.12+), NumPy `2.3.5`
- **Konfigurasi Eksperimen**: `lambda = 100.0`, `seed = 42`, `RNG = numpy.random.default_rng(42)`, `n_folds = 5`, `top_k = 10`, `positive_threshold = 4`, tie-break skor menurun lalu ID acuan menaik.

## 1. Perbandingan Pembersihan Data (Halaman 2 PDF)

| Indikator | Aktual | Acuan PDF | Selisih |
| --- | ---: | ---: | ---: |
| Rating awal | 100.000 | 100.000 | 0 |
| Pengguna awal | 943 | 943 | 0 |
| ID film awal | 1.682 | 1.682 | 0 |
| Sisa setelah hapus `unknown` (ID 267) | 99.991 | 99.991 | 0 |
| Sisa setelah deduplikasi `(judul, tahun)` | 99.684 | 99.684 | 0 |
| Jumlah film kanonik | 1.663 | 1.663 | 0 |
| Rating positif (4–5) | 55.198 | 55.198 | 0 |
| Rating 1 / 2 / 3 / 4 / 5 | 6.083 / 11.337 / 27.066 / 34.058 / 21.140 | 6.083 / 11.337 / 27.066 / 34.058 / 21.140 | 0 |

## 2. Perbandingan Pembagian 5-Fold (Halaman 5 PDF)

Strategi pembagian: untuk tiap pengguna (urut `user_id` menaik), pisahkan rating 4–5 dan 1–3 yang diurutkan stabil menurut `movie_id` menaik, acak masing-masing kelompok secara independen dengan `np.random.default_rng(42).permutation`, lalu distribusikan round-robin menggunakan offset global berlanjut.

| Fold | Rating Uji (Aktual / PDF) | Positif Uji (Aktual / PDF) | Pengguna Dievaluasi (Aktual / PDF) | Selisih |
| --- | ---: | ---: | ---: | ---: |
| 1 | 19.937 / 19.937 | 11.029 / 11.029 | 942 / 942 | 0 |
| 2 | 19.937 / 19.937 | 11.043 / 11.043 | 942 / 942 | 0 |
| 3 | 19.937 / 19.937 | 11.043 / 11.043 | 940 / 940 | 0 |
| 4 | 19.937 / 19.937 | 11.051 / 11.051 | 939 / 939 | 0 |
| 5 | 19.936 / 19.936 | 11.032 / 11.032 | 941 / 941 | 0 |

## 3. Perbandingan Metrik Rata-Rata 5-Fold Top-10 (Halaman 6 PDF)

| Model | Metrik | Aktual (4 desimal) | Acuan PDF | Simpangan Baku Sampel (`ddof=1`) | Status |
| --- | --- | ---: | ---: | ---: | --- |
| EASE (`λ=100`) | Precision@10 | 0,2572 | 0,2572 | 0,0031 (PDF: 0,0031) | MATCH |
| EASE (`λ=100`) | Recall@10 | 0,2840 | 0,2840 | 0,0061 (PDF: 0,0061) | MATCH |
| EASE (`λ=100`) | nDCG@10 | 0,3644 | 0,3644 | 0,0035 (PDF: 0,0035) | MATCH |
| EASE (`λ=100`) | Hit Rate@10 | 0,8627 | 0,8627 | 0,0104 (PDF: 0,0104) | MATCH |
| MostPopular | Precision@10 | 0,1344 | 0,1344 | 0,0033 | MATCH |
| MostPopular | Recall@10 | 0,1253 | 0,1253 | 0,0039 | MATCH |
| MostPopular | nDCG@10 | 0,1759 | 0,1759 | 0,0043 | MATCH |
| MostPopular | Hit Rate@10 | 0,6288 | 0,6288 | 0,0103 | MATCH |

## 4. Perbandingan Kelompok Panjang Riwayat Positif Latih (Halaman 7 PDF)

| Kelompok Positif Latih | Pasangan (Aktual / PDF) | Precision@10 (Aktual / PDF) | Recall@10 (Aktual / PDF) | Hit Rate@10 (Aktual / PDF) |
| --- | ---: | ---: | ---: | ---: |
| 0–19 | 1.586 / 1.586 | 11,14% / 11,14% | 38,22% / 38,22% | 71,75% / 71,75% |
| 20–49 | 1.531 / 1.531 | 21,09% / 21,09% | 27,47% / 27,47% | 88,44% / 88,44% |
| 50 atau lebih | 1.587 / 1.587 | 44,76% / 44,76% | 19,48% / 19,48% | 98,68% / 98,68% |

## 5. Verifikasi Contoh Pengguna Demo (Model Penuh)

- **ID 1**: 270 film dinilai (161 positif). Top-5: `Schindler's List` (`0,4767`), `One Flew Over the Cuckoo's Nest` (`0,4573`), `Trainspotting` (`0,4480`), `Leaving Las Vegas` (`0,4007`), `E.T. the Extra-Terrestrial` (`0,3900`). Cocok dengan Gambar 1 PDF.
- **ID 42**: 183 film dinilai (115 positif). Top-1: `The Rock` (ID 117, skor `0,6285`), kontribusi positif terbesar: `A Time to Kill` (`+0,0750`). Cocok dengan Gambar 2 PDF.
- **ID 685**: 20 film dinilai (0 positif). Fallback `Berdasarkan popularitas`, Top-1: `Star Wars` (`501` pengguna). Cocok dengan Gambar 4 PDF.

## 6. Catatan Keterbatasan & Cara Membaca Metrik

- **Keterbatasan split acak**: Pembagian 5-fold acak per pengguna menguji kemampuan merekonstruksi preferensi yang disembunyikan, belum mengukur prediksi kronologis masa depan (*temporal split*) maupun pengguna baru (*cold-start* murni tanpa riwayat).
- **Perbedaan Hit Rate@10 vs Precision@10**: `Hit Rate@10` (`86,27%`) mengukur proporsi pengguna yang memperoleh **minimal satu** film relevan di 10 besar, sedangkan `Precision@10` (`25,72%`) mengukur **proporsi rata-rata film relevan** di dalam daftar 10 rekomendasi (setara rata-rata ~2,57 film relevan dari 10 film).
- **Lingkungan Python**: Laporan PDF mencatat Python 3.12 + NumPy 2.3.5; eksekusi lokal menggunakan Python 3.14.3 + NumPy 2.3.5 dan tetap menghasilkan kecocokan penuh (`MATCH`). Kode dipertahankan kompatibel dengan Python 3.12 (`requires-python = ">=3.12,<3.15"`).
