# Eksperimen Fase 02 — Evaluasi Multi-K (`K = 5, 10, 20`) dan Pembanding Terpersonalisasi (`Item-KNN`)

Dokumen ini melaporkan hasil aktual eksperimen Fase 02 LAYAR pada dataset MovieLens 100K. Seluruh angka di bawah berasal langsung dari eksekusi [ml/experiments.py](../ml/experiments.py) yang tersimpan di `hasil/eksperimen/phase02/`. Modul evaluasi baseline [ml/evaluate.py](../ml/evaluate.py) dan artefak lama di `hasil/` dipertahankan utuh tanpa perubahan.

---

## 1. Tujuan Penelitian

Eksperimen Fase 02 menjawab dua pertanyaan akademik tambahan di luar evaluasi baseline Top-10:

1. **Konsistensi terhadap panjang daftar (`K = 5, 10, 20`)**: Bagaimana perilaku `Precision@K`, `Recall@K`, `nDCG@K`, dan `Hit Rate@K` ketika panjang daftar rekomendasi diperpendek (`K = 5`) dan diperpanjang (`K = 20`) pada peringkat yang identik?
2. **Pembanding terpersonalisasi (*personalized memory-based CF*)**: Apakah keunggulan **EASE** (*model-based collaborative filtering*) tetap konsisten ketika dibandingkan tidak hanya terhadap baseline non-personalisasi (**MostPopular**), tetapi juga terhadap baseline kolaboratif berbasis tetangga (**Item-KNN** *cosine similarity*)?

---

## 2. Rancangan Eksperimen

- **Cakupan matriks eksperimen**: `3` algoritma (`MostPopular`, `Item-KNN`, `EASE`) × `3` panjang daftar (`K = 5, 10, 20`) × `4` metrik (`Precision@K`, `Recall@K`, `nDCG@K`, `Hit Rate@K`) × `5` fold luar = **`36` kombinasi agregat** dan **`180` nilai metrik per fold**.
- **Pembagian fold identik**: Menggunakan generator fold deterministik yang sama dari `ml/evaluate.py` (`seed = 42`, `numpy.random.default_rng(42)`, stratifikasi terpisah untuk rating `4–5` dan `1–3` per pengguna lalu distribusi *round-robin* berlanjut).
- **Sidik jari pembagian fold (SHA-256)**:
  - Gabungan 5 fold (`99.684` interaksi): `b88eb63307f1bf7f9b18994b874821b36b1788103d5c9b8c5685207b5fd6359b`
  - Fold 1 (`19.937` uji / `11.029` positif): `a6714bf80a5265deb6abaa39d8eae1611fe8068df80a4d9bb6bf6a0e547527d4`
  - Fold 2 (`19.937` uji / `11.043` positif): `4570dd623d91296158fe234dd1810c1481970a8d76603f81b20e8cd555547196`
  - Fold 3 (`19.937` uji / `11.043` positif): `a8585c72e379cc70d7f1997d5dc1d0f9d2464620bb3aee68ea2249226d0b9454`
  - Fold 4 (`19.937` uji / `11.051` positif): `c2ea4787e3c384242a458202935f9c3a40c73bfee5520fb8008784bf5f70652c`
  - Fold 5 (`19.936` uji / `11.032` positif): `1b1356580912ca5f5474102b86c6880ca8c272a1661842f9817c99aa68cfc3ee`
- **Efisiensi dan konsistensi awalan**: Peringkat `Top-20` dihasilkan **satu kali** per `(pengguna, algoritma)` pada setiap fold, kemudian dipotong menjadi `Top-5`, `Top-10`, dan `Top-20` untuk menjamin `Top-5 ⊂ Top-10 ⊂ Top-20`.
- **Tanpa *negative sampling***: Seluruh katalog di luar film yang pernah dinilai pada data latih (`~seen_train`) dievaluasi sebagai kandidat.

---

## 3. Karakteristik Dataset

| Indikator | Nilai Terverifikasi |
| --- | ---: |
| Interaksi mentah (`u.data`) | 100.000 |
| Sisa setelah hapus `unknown` (ID 267) | 99.991 |
| Interaksi bersih setelah deduplikasi `(judul, tahun)` | 99.684 |
| Jumlah pengguna | 943 |
| Jumlah film kanonik | 1.663 |
| Interaksi positif (`rating ≥ 4`) | 55.198 (55,37%) |
| Interaksi non-positif (`rating 1–3`) | 44.486 (44,63%) |
| *Sparsity* matriks interaksi | 93,64% |
| Total pasangan pengguna–fold yang dievaluasi | 4.704 (11 pasangan dikecualikan karena 0 positif uji) |

---

## 4. Definisi Algoritma

1. **MostPopular (`ml/model.py`)**: Baseline non-personalisasi yang mengurutkan kandidat berdasarkan jumlah pengguna unik yang memberikan rating `4–5` pada data latih fold tersebut.
2. **Item-KNN (`ml/item_knn.py`)**: Baseline kolaboratif *memory-based* terpersonalisasi berbasis kemiripan kosinus (*cosine similarity*) pada matriks biner positif latih `X` dengan `neighbor_count = 40` tetangga positif teratas per film target.
3. **EASE (`ml/model.py`)**: Metode utama tugas (*model-based collaborative filtering*, Steck 2019) dengan `λ = 100,0` dan kendala diagonal nol.

> **Mengapa Item-KNN hanya pembanding dan EASE tetap model utama**: Tugas CLO 2 menuntut metode *model-based collaborative filtering* selain *matrix factorization*. EASE mempelajari seluruh bobot antarfilm secara global melalui optimisasi bentuk tertutup terregularisasi (`(XᵀX + λI)⁻¹`), sedangkan Item-KNN adalah pendekatan *memory-based* berbasis kemiripan lokal berpasangan yang berfungsi sebagai tolok ukur terpersonalisasi untuk menguji apakah pemodelan global EASE benar-benar memberi nilai tambah di atas kemiripan lokal.

---

## 5. Rumus Matematis & Contoh Manual Item-KNN

### Rumus EASE (`float64`)
$$G = X^\top X, \qquad P = (G + \lambda I)^{-1}, \qquad B_{ij} = -\frac{P_{ij}}{P_{jj}} \ (i \neq j), \qquad B_{jj} = 0, \qquad \text{scores}_u = X_u B$$

### Rumus Item-KNN Cosine (`float64`, `ml/item_knn.py`)
$$C = X^\top X, \qquad S_{ij} = \begin{cases} \dfrac{C_{ij}}{\sqrt{C_{ii} \cdot C_{jj}}} & \text{jika } C_{ii} C_{jj} > 0 \text{ dan } i \neq j \\ 0 & \text{lainnya} \end{cases}$$

- **Orientasi matriks bobot `W`**: Berukuran `n_items × n_items`. Kolom `j` (`W[:, j]`) menyimpan maksimal `N = 40` bobot kemiripan positif terbesar (`S[i, j] > 0`) bagi film target `j`, dengan aturan seri `item_id` kanonik menaik. Diagonal `W` bernilai `0,0`.
- **Skor pengguna**: $\text{scores}_u = X_u W$, sehingga $\text{scores}_u[j] = \sum_{i \in \text{pos}(u)} X_{ui} W_{ij}$.
- **Fallback & skor nol**: Jika pengguna memiliki `0` interaksi positif latih (*cold-start*), digunakan `MostPopular` (sama seperti EASE). Jika pengguna memiliki interaksi positif latih tetapi seluruh kandidat belum dinilai berskor `0,0` (tidak ada film positif pengguna yang masuk 40 tetangga teratas kandidat mana pun), skor tetap `0,0` dan `rank_candidates` mengurutkan deterministik menurut `movie_id` kanonik menaik. Pada seluruh `4.704` pasangan uji MovieLens 100K, kasus skor nol penuh tercatat sebanyak **`0` pasangan**.

### Contoh Perhitungan Manual Item-KNN (Dapat Diverifikasi Tangan)

Misalkan matriks latih biner `X` berukuran `3 pengguna × 4 film` dengan ID kanonik `[300, 100, 200, 400]` dan batas tetangga `neighbor_count = 2`:

| Pengguna | Film 0 (ID 300) | Film 1 (ID 100) | Film 2 (ID 200) | Film 3 (ID 400) |
| --- | :---: | :---: | :---: | :---: |
| U1 | 1 | 0 | 0 | 1 |
| U2 | 0 | 1 | 0 | 1 |
| U3 | 0 | 0 | 1 | 1 |

1. **Ko-okurensi terhadap target Film 3 (ID 400)**: $C_{0,3} = C_{1,3} = C_{2,3} = 1$, $C_{0,0} = C_{1,1} = C_{2,2} = 1$, $C_{3,3} = 3$.
2. **Kemiripan kosinus ke Film 3**: $S_{0,3} = S_{1,3} = S_{2,3} = \dfrac{1}{\sqrt{1 \cdot 3}} = \dfrac{1}{\sqrt{3}} \approx 0{,}577350$.
3. **Seleksi `neighbor_count = 2` dengan tie-break ID kanonik menaik**: Karena ketiga kemiripan seri pada $0{,}577350$, dua tetangga dengan ID terkecil dipertahankan pada kolom `W[:, 3]`: **ID 100 (indeks 1)** dan **ID 200 (indeks 2)**, sedangkan ID 300 (indeks 0) disetel `0,0`.
4. **Skor untuk pengguna uji**:
   - Pengguna A dengan riwayat positif `{ID 100, ID 200}` (`[0, 1, 1, 0]`): $\text{score}(\text{ID } 400) = 1 \cdot \frac{1}{\sqrt{3}} + 1 \cdot \frac{1}{\sqrt{3}} = \frac{2}{\sqrt{3}} \approx 1{,}154701$.
   - Pengguna B dengan riwayat positif `{ID 300}` (`[1, 0, 0, 0]`): $\text{score}(\text{ID } 400) = 1 \cdot 0 = 0{,}0$.

Contoh ini diverifikasi otomatis pada `tests/test_item_knn.py::test_neighbor_selection_deterministic_tie_break_and_matrix_orientation`.

---

## 6. Rasional Pemilihan Parameter

- **`λ = 100,0` (EASE)**: Dipertahankan tetap sesuai baseline Fase 01 agar regresi Top-10 terjaga dan tidak terjadi *data snooping* pada fold uji luar.
- **`neighbor_count = 40` (Item-KNN)**: Ditetapkan **sebelum melihat hasil eksperimen** sebagai nilai standar literatur untuk katalog ~1.600 item, dan dipisahkan secara tegas dari panjang daftar rekomendasi `K ∈ {5, 10, 20}`. Tidak dilakukan penyetelan `neighbor_count` memakai data uji luar.
- **Ambang positif `rating ≥ 4`**: Konsisten dengan baseline MovieLens 100K.

---

## 7. Prosedur Anti-Kebocoran Data (*Anti-Leakage*)

Seluruh invarian berikut ditegakkan oleh assertion eksplisit pada setiap fold (`hasil/eksperimen/phase02/experiment_validation.json`):

1. Himpunan pasangan latih dan uji saling lepas (`disjoint`) dan gabungannya tepat sama dengan `99.684` interaksi bersih.
2. `X_train`, `seen_train`, `B_fold` (EASE), `W_knn_fold` (Item-KNN), dan `pop_fold` (MostPopular) dibangun **hanya dari `train_ratings`** fold berjalan.
3. Tidak satu pun interaksi uji (baik rating `4–5` maupun `1–3`) masuk ke `seen_train`.
4. Masker kandidat (`~seen_train[u]`) dan populasi pengguna yang dievaluasi (`942 / 942 / 940 / 939 / 941`) **identik** untuk ketiga algoritma dan ketiga nilai `K`.
5. Diagonal matriks `B_fold` dan `W_knn_fold` terverifikasi `0,0`, seluruh skor terverifikasi bebas `NaN`/`Inf` sebelum masking, serta `28.224` pemeriksaan konsistensi awalan dan `28.224` pemeriksaan monotonisitas `Recall`/`Hit Rate` seluruhnya lulus.

---

## 8. Metrik Evaluasi

Untuk setiap pengguna dengan $r \ge 1$ film positif uji dan daftar Top-$K$ dengan $h$ kecocokan:

- $\text{Precision@}K = \dfrac{h}{K}$
- $\text{Recall@}K = \dfrac{h}{r}$
- $\text{Hit Rate@}K = \mathbb{I}(h > 0)$
- $\text{nDCG@}K = \dfrac{\sum_{p=1}^{K} \frac{\text{rel}_p}{\log_2(p + 1)}}{\sum_{p=1}^{\min(K, r)} \frac{1}{\log_2(p + 1)}}$ (relevansi biner $\text{rel}_p \in \{0, 1\}$)

Agregasi: rata-rata aritmetika per pengguna dalam satu fold, kemudian rata-rata tanpa bobot (*unweighted mean*) dari 5 nilai fold beserta simpangan baku sampel (`ddof = 1`).

---

## 9. Hasil per Fold (5 Fold × 3 Algoritma × 3 K = 180 Nilai Metrik)

| Fold | Algoritma | K | Pengguna Dinilai (Dikecualikan) | Precision@K | Recall@K | nDCG@K | Hit Rate@K |
| :---: | --- | :---: | :---: | ---: | ---: | ---: | ---: |
| 1 | MostPopular | 5 | 942 (1) | 0,1599 | 0,0712 | 0,1786 | 0,4894 |
| 1 | MostPopular | 10 | 942 (1) | 0,1326 | 0,1214 | 0,1716 | 0,6274 |
| 1 | MostPopular | 20 | 942 (1) | 0,1109 | 0,1993 | 0,1845 | 0,7389 |
| 1 | Item-KNN (N=40) | 5 | 942 (1) | 0,2873 | 0,1652 | 0,3313 | 0,7123 |
| 1 | Item-KNN (N=40) | 10 | 942 (1) | 0,2325 | 0,2562 | 0,3240 | 0,8291 |
| 1 | Item-KNN (N=40) | 20 | 942 (1) | 0,1791 | 0,3730 | 0,3401 | 0,9076 |
| 1 | EASE (λ=100) | 5 | 942 (1) | 0,3236 | 0,1940 | 0,3769 | 0,7760 |
| 1 | EASE (λ=100) | 10 | 942 (1) | 0,2572 | 0,2899 | 0,3683 | 0,8684 |
| 1 | EASE (λ=100) | 20 | 942 (1) | 0,1932 | 0,4046 | 0,3816 | 0,9246 |
| 2 | MostPopular | 5 | 942 (1) | 0,1607 | 0,0708 | 0,1815 | 0,4766 |
| 2 | MostPopular | 10 | 942 (1) | 0,1369 | 0,1243 | 0,1764 | 0,6168 |
| 2 | MostPopular | 20 | 942 (1) | 0,1161 | 0,2078 | 0,1914 | 0,7484 |
| 2 | Item-KNN (N=40) | 5 | 942 (1) | 0,2958 | 0,1652 | 0,3397 | 0,7314 |
| 2 | Item-KNN (N=40) | 10 | 942 (1) | 0,2399 | 0,2520 | 0,3301 | 0,8323 |
| 2 | Item-KNN (N=40) | 20 | 942 (1) | 0,1832 | 0,3704 | 0,3427 | 0,9257 |
| 2 | EASE (λ=100) | 5 | 942 (1) | 0,3149 | 0,1845 | 0,3684 | 0,7548 |
| 2 | EASE (λ=100) | 10 | 942 (1) | 0,2535 | 0,2751 | 0,3597 | 0,8514 |
| 2 | EASE (λ=100) | 20 | 942 (1) | 0,1922 | 0,3926 | 0,3722 | 0,9374 |
| 3 | MostPopular | 5 | 940 (3) | 0,1564 | 0,0756 | 0,1778 | 0,4989 |
| 3 | MostPopular | 10 | 940 (3) | 0,1296 | 0,1244 | 0,1714 | 0,6298 |
| 3 | MostPopular | 20 | 940 (3) | 0,1103 | 0,1985 | 0,1851 | 0,7511 |
| 3 | Item-KNN (N=40) | 5 | 940 (3) | 0,2889 | 0,1590 | 0,3287 | 0,7043 |
| 3 | Item-KNN (N=40) | 10 | 940 (3) | 0,2337 | 0,2461 | 0,3195 | 0,8128 |
| 3 | Item-KNN (N=40) | 20 | 940 (3) | 0,1825 | 0,3665 | 0,3367 | 0,8968 |
| 3 | EASE (λ=100) | 5 | 940 (3) | 0,3232 | 0,1866 | 0,3761 | 0,7734 |
| 3 | EASE (λ=100) | 10 | 940 (3) | 0,2574 | 0,2817 | 0,3636 | 0,8521 |
| 3 | EASE (λ=100) | 20 | 940 (3) | 0,1945 | 0,3945 | 0,3747 | 0,9223 |
| 4 | MostPopular | 5 | 939 (4) | 0,1627 | 0,0730 | 0,1886 | 0,5037 |
| 4 | MostPopular | 10 | 939 (4) | 0,1355 | 0,1243 | 0,1803 | 0,6251 |
| 4 | MostPopular | 20 | 939 (4) | 0,1136 | 0,2114 | 0,1955 | 0,7614 |
| 4 | Item-KNN (N=40) | 5 | 939 (4) | 0,2841 | 0,1564 | 0,3258 | 0,7103 |
| 4 | Item-KNN (N=40) | 10 | 939 (4) | 0,2348 | 0,2476 | 0,3212 | 0,8253 |
| 4 | Item-KNN (N=40) | 20 | 939 (4) | 0,1822 | 0,3674 | 0,3377 | 0,9116 |
| 4 | EASE (λ=100) | 5 | 939 (4) | 0,3220 | 0,1904 | 0,3727 | 0,7732 |
| 4 | EASE (λ=100) | 10 | 939 (4) | 0,2559 | 0,2841 | 0,3630 | 0,8669 |
| 4 | EASE (λ=100) | 20 | 939 (4) | 0,1931 | 0,3983 | 0,3760 | 0,9244 |
| 5 | MostPopular | 5 | 941 (2) | 0,1577 | 0,0720 | 0,1805 | 0,4835 |
| 5 | MostPopular | 10 | 941 (2) | 0,1376 | 0,1319 | 0,1799 | 0,6451 |
| 5 | MostPopular | 20 | 941 (2) | 0,1116 | 0,2025 | 0,1886 | 0,7641 |
| 5 | Item-KNN (N=40) | 5 | 941 (2) | 0,2922 | 0,1568 | 0,3225 | 0,7056 |
| 5 | Item-KNN (N=40) | 10 | 941 (2) | 0,2400 | 0,2573 | 0,3201 | 0,8353 |
| 5 | Item-KNN (N=40) | 20 | 941 (2) | 0,1835 | 0,3746 | 0,3351 | 0,9118 |
| 5 | EASE (λ=100) | 5 | 941 (2) | 0,3216 | 0,1920 | 0,3718 | 0,7864 |
| 5 | EASE (λ=100) | 10 | 941 (2) | 0,2621 | 0,2892 | 0,3673 | 0,8746 |
| 5 | EASE (λ=100) | 20 | 941 (2) | 0,1946 | 0,4015 | 0,3776 | 0,9320 |

*(Nilai presisi penuh tersimpan di `hasil/eksperimen/phase02/metrics_per_fold.csv`.)*

---

## 10–11. Hasil Agregat & Simpangan Baku Sampel (`ddof = 1`, 36 Kombinasi)

| K | Algoritma | Precision@K (±SD) | Recall@K (±SD) | nDCG@K (±SD) | Hit Rate@K (±SD) |
| :---: | --- | ---: | ---: | ---: | ---: |
| **5** | MostPopular | 0,1595 (±0,0025) | 0,0725 (±0,0019) | 0,1814 (±0,0043) | 0,4904 (±0,0110) |
| **5** | Item-KNN (cosine, N=40) | 0,2897 (±0,0045) | 0,1605 (±0,0044) | 0,3296 (±0,0065) | 0,7128 (±0,0109) |
| **5** | **EASE (λ=100)** | **0,3210 (±0,0036)** | **0,1895 (±0,0039)** | **0,3732 (±0,0035)** | **0,7728 (±0,0114)** |
| **10** | MostPopular | 0,1344 (±0,0033) | 0,1253 (±0,0039) | 0,1759 (±0,0043) | 0,6288 (±0,0103) |
| **10** | Item-KNN (cosine, N=40) | 0,2362 (±0,0035) | 0,2518 (±0,0050) | 0,3230 (±0,0043) | 0,8270 (±0,0087) |
| **10** | **EASE (λ=100)** | **0,2572 (±0,0031)** | **0,2840 (±0,0061)** | **0,3644 (±0,0035)** | **0,8627 (±0,0104)** |
| **20** | MostPopular | 0,1125 (±0,0024) | 0,2039 (±0,0055) | 0,1890 (±0,0046) | 0,7528 (±0,0102) |
| **20** | Item-KNN (cosine, N=40) | 0,1821 (±0,0018) | 0,3704 (±0,0035) | 0,3385 (±0,0030) | 0,9107 (±0,0104) |
| **20** | **EASE (λ=100)** | **0,1935 (±0,0010)** | **0,3983 (±0,0049)** | **0,3764 (±0,0035)** | **0,9281 (±0,0063)** |

---

## 12–13. Selisih Absolut & Peningkatan Relatif EASE

### EASE (`λ = 100`) dibanding MostPopular

| K | Precision (Abs / Rel) | Recall (Abs / Rel) | nDCG (Abs / Rel) | Hit Rate (Abs / Rel) |
| :---: | ---: | ---: | ---: | ---: |
| **5** | +0,1616 (+101,31%) | +0,1170 (+161,36%) | +0,1918 (+105,72%) | +0,2823 (+57,56%) |
| **10** | +0,1228 (+91,34%) | +0,1587 (+126,71%) | +0,1885 (+107,13%) | +0,2338 (+37,19%) |
| **20** | +0,0810 (+72,00%) | +0,1944 (+95,36%) | +0,1874 (+99,12%) | +0,1754 (+23,30%) |

### EASE (`λ = 100`) dibanding Item-KNN (`cosine, N = 40`)

| K | Precision (Abs / Rel) | Recall (Abs / Rel) | nDCG (Abs / Rel) | Hit Rate (Abs / Rel) |
| :---: | ---: | ---: | ---: | ---: |
| **5** | +0,0314 (+10,83%) | +0,0290 (+18,06%) | +0,0436 (+13,23%) | +0,0600 (+8,41%) |
| **10** | +0,0210 (+8,91%) | +0,0322 (+12,77%) | +0,0414 (+12,82%) | +0,0357 (+4,32%) |
| **20** | +0,0114 (+6,28%) | +0,0279 (+7,54%) | +0,0379 (+11,21%) | +0,0174 (+1,91%) |

---

## 14. Interpretasi Perilaku Top-K

![Perbandingan 3 Algoritma pada Top-10](../hasil/eksperimen/phase02/algorithm_comparison_top10.png)

![Perbandingan nDCG@K pada K = 5, 10, 20](../hasil/eksperimen/phase02/ndcg_comparison.png)

1. **Hierarki algoritma konsisten di seluruh `K` dan fold**: Di seluruh `5` fold, `3` panjang daftar, dan `4` metrik, urutannya selalu `EASE (λ=100) > Item-KNN (cosine, N=40) > MostPopular`. Personalisasi lokal Item-KNN sudah memberi lompatan besar atas MostPopular (`nDCG@10` naik dari `0,1759` ke `0,3230`), namun optimisasi global terregularisasi EASE masih menambah margin `+0,0414` (+12,82% relatif pada `nDCG@10`).
2. **Trade-off Precision vs Recall/Hit Rate**: Saat `K` bertambah dari `5` → `10` → `20`, `Precision@K` menurun untuk semua model (EASE: `0,3210` → `0,2572` → `0,1935`) karena penyebut `K` membesar sementara posisi bawah lebih sulit mengandung film relevan. Sebaliknya, `Recall@K` (EASE: `0,1895` → `0,2840` → `0,3983`) dan `Hit Rate@K` (EASE: `0,7728` → `0,8627` → `0,9281`) naik secara monoton sesuai sifat matematisnya.
3. **Temuan non-monoton pada `nDCG@K` (perlu dicatat)**: Pada ketiga algoritma, rata-rata `nDCG@K` sedikit turun dari `K = 5` ke `K = 10` lalu naik kembali di `K = 20` (EASE: `0,3732` → `0,3644` → `0,3764`; Item-KNN: `0,3296` → `0,3230` → `0,3385`; MostPopular: `0,1814` → `0,1759` → `0,1890`). Hal ini wajar secara matematis: pada pengguna dengan $5 < r \le 10$ positif uji, `IDCG@10` masih bertumbuh dibanding `IDCG@5` sementara posisi `6–10` tidak selalu memperoleh kecocokan sepadan; sedangkan pada `K = 20`, banyak pengguna sudah mencapai plafon $\text{IDCG} = \text{IDCG}(r)$ sehingga setiap kecocokan tambahan di posisi `11–20` menaikkan `DCG` tanpa menaikkan penyebut `IDCG`.
4. **Keunggulan EASE paling terasa pada `K` kecil (`K = 5`)**: Selisih relatif EASE atas Item-KNN pada `Precision` dan `Recall` paling besar di `K = 5` (+10,83% dan +18,06%) dan menyempit di `K = 20` (+6,28% dan +7,54%), menandakan EASE lebih akurat menempatkan film relevan tepat di jajaran paling atas.

---

## 15. Kekuatan dan Keterbatasan

- **Kekuatan**: Evaluasi dilakukan pada 5 fold yang identik dan terverifikasi hash SHA-256, tanpa *negative sampling*, dengan regresi baseline 0,0 delta terhadap `hasil/ringkasan.json`, serta seluruh 36 kombinasi agregat dan 180 nilai fold lengkap.
- **Keterbatasan**:
  1. Perbandingan antar-algoritma bersifat **deskriptif** (rata-rata 5 fold ± SD sampel); laporan ini **tidak mengklaim signifikansi statistik formal** karena belum dilakukan uji hipotesis berpasangan per pengguna (*paired t-test* / *Wilcoxon signed-rank*).
  2. `neighbor_count = 40` pada Item-KNN ditetapkan *a priori* tanpa penyetelan hiperparameter internal; penyetelan `λ` EASE dan uji sensitivitas ambang rating dijadwalkan terpisah pada Fase 03.
  3. Split 5-fold acak per pengguna belum mengukur generalisasi temporal (*chronological split*) maupun *cold-start* pengguna baru murni.

---

## 16. Perintah Reproduksi (Windows PowerShell)

```powershell
$env:LAYAR_DATA_MODE = "local"
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"

# Jalankan eksperimen Fase 02 (mengekspor ke hasil/eksperimen/phase02/)
uv run --frozen python -m ml.experiments

# Jalankan seluruh pengujian otomatis & linter
uv run --frozen pytest -q
uv run --frozen ruff check ml apps/api tests
```
