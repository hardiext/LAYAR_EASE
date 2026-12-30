# Bank 40 Pertanyaan Penguji & Jawaban Teknis — LAYAR EASE (Revisi Fase 04B)

Dokumen ini berisi **40 pertanyaan akademik terstruktur** (Q01–Q40) untuk persiapan sidang dan presentasi tugas kelompok CLO 2 Sistem Pemberi Rekomendasi (**LAYAR EASE** pada MovieLens 100K). Seluruh angka merujuk langsung pada berkas hasil eksperimen terverifikasi (`hasil/ringkasan.json`, `hasil/eksperimen/phase02/`, `hasil/eksperimen/phase03/`, dan `hasil/eksperimen/phase04/final_model_selection.json`), serta memisahkan secara tegas tiga konteks model: **baseline historis `λ = 100`**, **Nested CV 5×3 (`λ = 500`)**, dan **seleksi model akhir 5-fold CV (`λ = 200`)**.

---

## Bagian I — Masalah & Dataset (Pertanyaan 1–5)

### Q01. Masalah apa yang diselesaikan oleh LAYAR dan mengapa pendekatan collaborative filtering dipilih?
1. **Jawaban lisan singkat (20–30 detik)**: LAYAR membantu pengguna aktif menemukan film relevan yang belum pernah dinilai dari katalog 1.663 film MovieLens 100K. Kami memilih *collaborative filtering* karena pola kesukaan bersama antar pengguna menangkap kemiripan selera implisit tanpa bergantung pada metadata konten seperti genre atau sinopsis.
2. **Penjelasan teknis**: Pada matriks interaksi pengguna–film yang sangat jarang (*sparsity* 93,64%), kesamaan perilaku rating antar pengguna menyediakan sinyal preferensi yang lebih kaya dibanding pencocokan genre kasar. Metode *model-based* EASE mempelajari bobot antarfilm secara global dari seluruh matriks biner positif `X`.
3. **Bukti proyek**: Pada Top-10 5-fold CV baseline historis (`λ = 100`), EASE mencapai `Precision@10 = 0,2572` (rata-rata ~2,57 film relevan dari 10) dibanding `MostPopular = 0,1344` (~1,34 film relevan).
4. **Pertanyaan lanjutan yang mungkin muncul**: Bagaimana jika ada pengguna baru yang belum punya rating sama sekali?
5. **Jawaban keliru yang harus dihindari**: Mengklaim bahwa LAYAR menggunakan sinopsis atau poster TMDB sebagai fitur rekomendasi (TMDB murni visual opsional).

### Q02. Mengapa dataset MovieLens 100K berkurang dari 100.000 menjadi 99.684 interaksi bersih?
1. **Jawaban lisan singkat**: Ada dua tahap pembersihan deterministik: pertama, membuang 9 rating pada film berjudul `unknown` (ID 267) sehingga tersisa 99.991; kedua, menggabungkan 18 kelompok duplikat `(judul, tahun)` identik dan menghapus 307 rating ganda oleh pengguna yang sama, menghasilkan 99.684 interaksi dan 1.663 film kanonik.
2. **Penjelasan teknis**: Dalam `ml/data.py`, duplikat judul-tahun eksak digabungkan ke `min(original_item_id)` tanpa *fuzzy matching*. Jika satu pengguna menilai film kanonik tersebut lebih dari sekali, sistem memilih `timestamp` terbaru dan memutus seri dengan `original_item_id` terkecil.
3. **Bukti proyek**: `hasil/ringkasan.json` (`cleaning_stats`: `raw_ratings = 100000`, `unknown_ratings_removed = 9`, `duplicate_ratings_removed = 307`, `clean_ratings = 99684`, `clean_items = 1663`).
4. **Pertanyaan lanjutan**: Mengapa tidak menggunakan *fuzzy matching* untuk judul film?
5. **Jawaban keliru yang harus dihindari**: Menyebut pengurangan data sebagai "sampling acak" atau membuang data karena *outlier*.

### Q03. Mengapa ambang rating ≥ 4 dipilih sebagai definisi interaksi positif?
1. **Jawaban lisan singkat**: Pada skala bintang 1–5 MovieLens, rating 4 dan 5 secara semantik menyatakan pengguna menyukai film tersebut, sedangkan rating 1–3 cenderung netral atau tidak suka. Ambang ≥ 4 juga menjaga 55.198 interaksi positif (55,37%) dengan cakupan evaluasi 99,77% pasangan pengguna–fold.
2. **Penjelasan teknis**: Eksperimen sensitivitas Fase 03 menunjukkan bahwa ambang ≥ 3 memasukkan 27.066 rating netral (bintang 3) sehingga mengubah definisi relevansi dan menaikkan metrik secara numerik, sedangkan ambang ≥ 5 menyisihkan 666 pasangan pengguna–fold dan memicu 39 fallback *cold-start*.
3. **Bukti proyek**: `hasil/eksperimen/phase03/threshold_sensitivity.csv` (≥ 3: 82.264 positif; ≥ 4: 55.198 positif, 940,8 pengguna/fold; ≥ 5: 21.140 positif, 809,8 pengguna/fold).
4. **Pertanyaan lanjutan**: Mengapa tidak memilih ambang ≥ 3 padahal `nDCG@10`-nya lebih tinggi (`0,4131` vs `0,3644`)?
5. **Jawaban keliru yang harus dihindari**: Menganggap ambang rating adalah hiperparameter yang dipilih berdasarkan metrik tertinggi.

### Q04. Apa fungsi matriks Seen dan mengapa rating rendah (1–3) tidak dibuang sepenuhnya?
1. **Jawaban lisan singkat**: Matriks `Seen` menandai seluruh film yang pernah dinilai pengguna (rating 1–5) agar tidak direkomendasikan kembali. Rating 1–3 tidak dimasukkan sebagai sinyal positif di matriks `X`, tetapi tetap disimpan di `Seen` agar film yang sudah ditonton dan tidak disukai tidak muncul lagi.
2. **Penjelasan teknis**: `build_interaction_matrices` di `ml/data.py` membangun dua matriks terpisah: `X` (`float64`, bernilai `1,0` hanya untuk `rating ≥ 4`) dan `seen` (`bool`, bernilai `True` untuk seluruh `rating 1–5`). Pada inferensi dan evaluasi, `rank_candidates` menyaring `~seen[u]` sebelum pengurutan.
3. **Bukti proyek**: Diverifikasi unit test `tests/test_data_and_model.py::test_low_rating_excluded_from_X_but_masked_in_seen_and_non_contiguous_ids` dan `ml/tuning.py` (memastikan `seen` identik pada ambang 3, 4, dan 5).
4. **Pertanyaan lanjutan**: Bagaimana dengan film yang belum dinilai (kosong di matriks)? Apakah dianggap tidak disukai?
5. **Jawaban keliru yang harus dihindari**: Menyebut nilai `0` pada `X` berarti pengguna pasti membenci film tersebut (ketiadaan rating bersifat *missing not at random* atau belum ditonton).

### Q05. Apa keterbatasan historis dataset MovieLens 100K terhadap skenario dunia nyata?
1. **Jawaban lisan singkat**: MovieLens 100K dikumpulkan pada tahun 1997–1998, berukuran relatif kecil (943 pengguna, 1.663 film), dan setiap pengguna memiliki minimal 20 rating. Oleh karena itu, hasil evaluasi tidak dapat langsung digeneralisasi ke platform streaming modern berskala jutaan pengguna atau pengguna baru tanpa riwayat.
2. **Penjelasan teknis**: Katalog klasik 1997–1998 memiliki distribusi popularitas dan perilaku konsumsi berbeda dari sistem modern. Selain itu, seleksi pengguna dengan minimal 20 rating membuat skenario *pure cold-start* pengguna baru jarang muncul.
3. **Bukti proyek**: Tercatat eksplisit di `docs/reproduksi.md`, `docs/eksperimen-phase03.md`, dan Bab V laporan akhir.
4. **Pertanyaan lanjutan**: Bagaimana cara menguji kesiapan untuk interaksi masa depan?
5. **Jawaban keliru yang harus dihindari**: Mengklaim `Hit Rate@10` offline 86,27% berarti 86% pengguna aplikasi produksi baru pasti puas.

---

## Bagian II — Matematika EASE (Pertanyaan 6–13)

### Q06. Mengapa EASE diklasifikasikan sebagai model-based collaborative filtering?
1. **Jawaban lisan singkat**: Karena EASE mempelajari matriks parameter bobot global `B` berukuran `1.663 × 1.663` melalui optimisasi fungsi objektif terregularisasi pada data latih. Saat inferensi, sistem tidak lagi mencari tetangga secara *lazy*, melainkan langsung mengalikan vektor pengguna `X[u]` dengan matriks parameter `B`.
2. **Penjelasan teknis**: Berbeda dari *memory-based CF* (seperti Item-KNN yang menghitung kemiripan lokal berpasangan), EASE menyelesaikan masalah optimisasi kuadrat terkecil terregularisasi `min_B ||X − XB||_F² + λ||B||_F²` dengan kendala `diag(B) = 0` untuk memprediksi seluruh kolom secara simultan.
3. **Bukti proyek**: `ml/model.py::fit_ease` menghasilkan artefak parameter `B` (`model_arrays.npz`) yang dimuat sekali saat startup API.
4. **Pertanyaan lanjutan**: Apa bedanya dengan *autoencoder* jaringan saraf dalam?
5. **Jawaban keliru yang harus dihindari**: Menyebut EASE sebagai *memory-based* hanya karena `B` berbentuk matriks item × item.

### Q07. Mengapa EASE tidak termasuk metode matrix factorization (MF)?
1. **Jawaban lisan singkat**: *Matrix factorization* seperti SVD atau ALS memecah matriks interaksi menjadi dua matriks faktor laten berdimensi rendah `U` (pengguna × faktor) dan `V` (film × faktor). EASE tidak membentuk ruang faktor laten sama sekali; EASE mempelajari bobot linear langsung antarfilm `B` dalam bentuk tertutup.
2. **Penjelasan teknis**: MF mengoptimalkan aproksimasi peringkat rendah (*low-rank*) `X ≈ U Vᵀ` yang umumnya non-konveks dan memerlukan iterasi (SGD/ALS). Sebaliknya, objektif EASE bersifat konveks penuh dalam `B` dengan solusi analitik eksak tanpa dimensi laten `k`.
3. **Bukti proyek**: `ml/model.py::fit_ease` tidak memiliki parameter jumlah faktor laten maupun loop pelatihan iteratif; langsung menyelesaikan sistem linear `(G + λI) P = I`.
4. **Pertanyaan lanjutan**: Apa keuntungan praktis tidak memakai faktor laten pada katalog 1.663 film?
5. **Jawaban keliru yang harus dihindari**: Menyebut EASE sebagai variasi SVD atau NMF.

### Q08. Mengapa elemen diagonal matriks bobot B wajib bernilai nol (diag(B) = 0)?
1. **Jawaban lisan singkat**: Tanpa kendala diagonal nol, solusi optimal untuk meminimalkan `||X − XB||_F²` akan mengarah ke matriks identitas (`B = I`), di mana setiap film hanya memprediksi dirinya sendiri dengan kesalahan nol tetapi tidak mampu merekomendasikan film baru.
2. **Penjelasan teknis**: Kendala `diag(B) = 0` memaksa model merekonstruksi minat terhadap film `j` semata-mata dari kombinasi linear film lain `i ≠ j` (Steck, 2019). Secara matematis, kendala ini diselesaikan lewat pengali Lagrange menghasilkan `B_ij = −P_ij / P_jj` untuk `i ≠ j` dan `B_jj = 0`.
3. **Bukti proyek**: `ml/model.py` (`np.fill_diagonal(B, 0.0)`) serta validasi `np.all(np.diag(B) == 0.0)` pada `ml/artifacts.py` dan `ml/evaluate.py`.
4. **Pertanyaan lanjutan**: Apa akibatnya jika diagonal `B` tidak dinolkan sebelum atau sesudah membagi dengan `diag(P)`?
5. **Jawaban keliru yang harus dihindari**: Menjawab bahwa diagonal nol hanya untuk "menghemat memori".

### Q09. Bagaimana solusi bentuk tertutup EASE diturunkan hingga menghasilkan B = −P / diag(P)?
1. **Jawaban lisan singkat**: Dengan menambahkan pengali Lagrange `γ` untuk kendala `diag(B) = 0` pada fungsi objektif `||X − XB||_F² + λ||B||_F²`, turunan terhadap `B` disamakan dengan nol menghasilkan `B̂ = I − P · diag(γ)`, di mana `P = (XᵀX + λI)⁻¹`. Syarat `diag(B̂) = 0` memberi `γ_j = 1 / P_jj`, sehingga `B_ij = −P_ij / P_jj` untuk `i ≠ j`.
2. **Penjelasan teknis**: Karena `G = XᵀX` positif semidefinit dan `λ > 0`, matriks `G + λI` pasti positif definit dan selalu memiliki invers tunggal `P`, dengan elemen diagonal `P_jj > 0`.
3. **Bukti proyek**: Terverifikasi pada contoh manual 5×5 lengkap di Lampiran laporan akhir (`Laporan_LAYAR_EASE_04B.docx`) dan unit test `tests/test_data_and_model.py::test_ease_manual_math_zero_diagonal_tie_break_and_signed_contributions`.
4. **Pertanyaan lanjutan**: Mengapa `P_jj` dijamin tidak bernilai nol?
5. **Jawaban keliru yang harus dihindari**: Menulis rumus pembagian per baris (`-P / diag(P)[:, None]`) alih-alih per kolom (`-P / diag(P)[None, :]`).

### Q10. Mengapa implementasi menggunakan np.linalg.solve(G + λI, I) bukan np.linalg.inv(G + λI)?
1. **Jawaban lisan singkat**: Secara matematis keduanya mencari matriks presisi `P = (G + λI)⁻¹` yang sama, tetapi `np.linalg.solve` menyelesaikan sistem persamaan linear `(G + λI) P = I` melalui faktorisasi LU secara langsung dalam presisi `float64`, sehingga lebih stabil secara numerik dan menjadi praktik standar komputasi linear.
2. **Penjelasan teknis**: `np.linalg.solve` menghindari langkah inversi eksplisit yang lebih rentan terhadap galat pembulatan pada matriks berkondisi buruk dan menjaga kesesuaian penuh dengan spesifikasi proyek.
3. **Bukti proyek**: `ml/model.py::fit_ease` menggunakan `np.linalg.solve(G + float(reg) * identity, identity)` dan menghasilkan selisih `0,0` hingga 4 desimal terhadap PDF acuan.
4. **Pertanyaan lanjutan**: Apakah presisi `float32` cukup untuk EASE?
5. **Jawaban keliru yang harus dihindari**: Mengklaim `np.linalg.solve` dan `np.linalg.inv` menghitung rumus matematika yang berbeda.

### Q11. Mengapa skor EASE bukan probabilitas dan bisa bernilai negatif atau lebih dari 1?
1. **Jawaban lisan singkat**: Skor EASE dihitung sebagai hasil kali titik linear `X[u] @ B` tanpa fungsi aktivasi sigmoid atau softmax. Bobot `B[i, j]` dapat bernilai positif maupun negatif, sehingga jumlahnya hanya menunjukkan urutan kekuatan rekonstruksi relatif, bukan peluang 0–100%.
2. **Penjelasan teknis**: Pada model akhir (`λ = 200`), skor Pengguna #42 untuk *The Rock* adalah `0,6849` (jumlah 68 kontribusi positif `+0,9822` dan 47 kontribusi negatif `−0,2973`). Pada baseline historis (`λ = 100`), skornya `0,6285` (`+1,1624` dan `−0,5339`). Kedua nilai ini tidak terkalibrasi sebagai probabilitas.
3. **Bukti proyek**: `ml/model.py::explain_recommendation` dan antarmuka LAYAR yang menampilkan label eksplisit *"Nilai urutan model, bukan persentase"*.
4. **Pertanyaan lanjutan**: Bagaimana cara menjelaskan skor tersebut ke pengguna awam?
5. **Jawaban keliru yang harus dihindari**: Mengubah skor `0,6849` atau `0,6285` menjadi "kecocokan 68,49%" atau "62,85%" di presentasi.

### Q12. Bagaimana mekanisme penjelasan "Kenapa film ini?" bekerja secara matematis?
1. **Jawaban lisan singkat**: Karena skor EASE bersifat linear (`score(u, j) = Σ X_ui · B_ij` untuk seluruh film positif `i` milik pengguna `u`), kita dapat memecah skor akhir secara eksak menjadi kontribusi per film positif dalam riwayat pengguna. LAYAR menampilkan maksimal 3 kontribusi positif terbesar sekaligus mencantumkan total kontribusi positif dan negatif agar pengguna melihat sumber skor secara utuh.
2. **Penjelasan teknis**: `explain_recommendation` menghitung `signed_contribs = user_x[pos_idx] * B[pos_idx, target_idx]` dan memastikan jumlah seluruh kontribusi bertanda sama dengan `raw_score` hingga toleransi `< 1e-10`.
3. **Bukti proyek**: Untuk Pengguna #42 → *The Rock* (ID 117): pada model akhir (`λ = 200`), 3 kontribusi positif terbesar adalah *A Time to Kill* (`+0,0592`), *Mission: Impossible* (`+0,0542`), dan *Independence Day (ID4)* (`+0,0498`); pada baseline historis (`λ = 100`), 3 kontribusi terbesarnya adalah *A Time to Kill* (`+0,0750`), *Mission: Impossible* (`+0,0658`), dan *Executive Decision* (`+0,0510`).
4. **Pertanyaan lanjutan**: Apa yang ditampilkan jika tidak ada kontribusi positif sama sekali?
5. **Jawaban keliru yang harus dihindari**: Mengklaim 3 film teratas adalah satu-satunya penyebab skor (padahal seluruh film positif pengguna ikut menyumbang positif maupun negatif).

### Q13. Bagaimana parameter regularisasi λ memengaruhi perilaku model EASE?
1. **Jawaban lisan singkat**: Parameter `λ` mengendalikan penalti L2 pada besarnya bobot `B`. Semakin besar `λ`, bobot antarfilm semakin disusutkan mendekati nol dan invers matriks menjadi lebih stabil. Pada validasi internal 3-fold Nested CV (Fase 03), `λ = 500` memberi rata-rata `nDCG@10` internal tertinggi (`0,2817`), sedangkan pada 5-fold CV data pengembangan penuh `seed = 142` (Fase 04), `λ = 200` mencapai `0,3733` (unggul tipis sekitar `0,0019` di atas `λ = 500` sebesar `0,3714`).
2. **Penjelasan teknis**: Penambahan `λI` pada diagonal Gram `G` mengatur tingkat penyusutan (*shrinkage*) bobot terhadap ko-okurensi item. Kurva validasi saja menunjukkan kinerja puncak pada kandidat yang diuji (`500` pada protokol 5×3 dan `200` pada protokol 5-fold penuh), tanpa sendirinya membuktikan batas *overfitting* atau *underfitting* secara kausal.
3. **Bukti proyek**: `hasil/eksperimen/phase03/ease_inner_results.csv` (`λ = 500` terbaik di 5/5 fold) dan `hasil/eksperimen/phase04/final_model_selection.json` (`λ = 200` mencapai `0,37330986` vs `λ = 500` sebesar `0,37138274`).
4. **Pertanyaan lanjutan**: Apakah `λ = 500` atau `λ = 200` pasti paling baik untuk semua dataset?
5. **Jawaban keliru yang harus dihindari**: Mengklaim tanpa bukti kurva latih-vs-uji bahwa `λ = 10` "membuktikan *overfitting*" atau `λ = 1000` "membuktikan *underfitting*".

---

## Bagian III — Item-KNN & MostPopular (Pertanyaan 14–18)

### Q14. Mengapa MostPopular digunakan sebagai baseline pertama dan juga sebagai fallback?
1. **Jawaban lisan singkat**: MostPopular adalah tolok ukur non-personalisasi yang mengurutkan film berdasarkan jumlah pengguna unik berating 4–5 di data latih. Ia penting untuk membuktikan bahwa personalisasi EASE benar-benar lebih baik dari rekomendasi umum, sekaligus menjadi fallback jujur bagi pengguna tanpa rating positif seperti ID 685.
2. **Penjelasan teknis**: Tanpa baseline popularitas, metrik absolut sulit ditafsirkan. Pada MovieLens 100K, MostPopular mencapai `Hit Rate@10 = 0,6288` karena film sangat populer seperti *Star Wars* disukai banyak orang; EASE baseline (`λ = 100`) meningkatkan angka itu ke `0,8627` (+23,38 poin persentase).
3. **Bukti proyek**: `ml/model.py::fit_most_popular` dan hasil pengguna #685 (*Star Wars*, 501 penyuka, label *Berdasarkan popularitas*).
4. **Pertanyaan lanjutan**: Apakah MostPopular tetap menyaring film yang sudah ditonton pengguna?
5. **Jawaban keliru yang harus dihindari**: Menyebut fallback MostPopular sebagai "rekomendasi personalisasi".

### Q15. Mengapa Item-KNN cosine ditambahkan sebagai pembanding kedua pada Fase 02?
1. **Jawaban lisan singkat**: Mengalahkan MostPopular saja belum cukup membuktikan keunggulan EASE sebagai metode *model-based*, karena baseline non-personalisasi relatif mudah dilewati. Item-KNN *cosine* menghadirkan pembanding *memory-based* terpersonalisasi pada matriks biner dan himpunan kandidat yang identik.
2. **Penjelasan teknis**: Item-KNN menghitung kemiripan kosinus lokal `S_ij = C_ij / √(C_ii · C_jj)` dengan diagonal nol dan memilih top-`N` tetangga positif per film target. Hasilnya menunjukkan personalisasi lokal menaikkan `nDCG@10` dari `0,1759` ke `0,3230` (`N = 40`) dan `0,3368` (`N = 100`), namun EASE tetap lebih tinggi (`0,3644` tetap; `0,3722` tuned).
3. **Bukti proyek**: `ml/item_knn.py` dan `hasil/eksperimen/phase02/metrics_summary.csv` serta `hasil/eksperimen/phase03/comparison_summary.csv`.
4. **Pertanyaan lanjutan**: Mengapa Item-KNN tidak menggantikan EASE sebagai model utama?
5. **Jawaban keliru yang harus dihindari**: Menyebut Item-KNN sebagai metode *model-based*.

### Q16. Apa perbedaan antara jumlah tetangga N pada Item-KNN dan panjang daftar rekomendasi K?
1. **Jawaban lisan singkat**: `N` (`neighbor_count`, misal 40 atau 100) adalah jumlah film tetangga paling mirip yang dipertahankan per film target saat membangun model Item-KNN, sedangkan `K` (`5`, `10`, `20`) adalah panjang daftar film rekomendasi yang disajikan dan dievaluasi untuk pengguna.
2. **Penjelasan teknis**: Dalam `ml/item_knn.py`, `N` membatasi banyaknya elemen tak-nol pada setiap kolom `W[:, j]`. Setelah skor `X_user @ W` diperoleh, barulah `rank_candidates` memotong daftar peringkat teratas sepanjang `K`.
3. **Bukti proyek**: `ml/experiments.py` menjaga `neighbor_count = 40` tetap sementara mengevaluasi `K = 5, 10, 20` secara simultan.
4. **Pertanyaan lanjutan**: Bagaimana aturan pemutusan seri saat memilih `N` tetangga?
5. **Jawaban keliru yang harus dihindari**: Menyamakan `N` dengan `K` (misal mengira `N = 40` berarti menampilkan 40 rekomendasi).

### Q17. Mengapa N = 100 pada Item-KNN Tuned tidak boleh diklaim sebagai nilai optimal global?
1. **Jawaban lisan singkat**: Karena `N = 100` adalah batas atas (*upper boundary*) dari grid kandidat yang diuji `[10, 20, 40, 60, 80, 100]`. Kurva validasi internal masih sedikit naik dari `N = 80` (`0,2501`) ke `N = 100` (`0,2518`), sehingga nilai yang lebih besar di luar grid belum diuji.
2. **Penjelasan teknis**: Secara ilmiah, kandidat terbaik di ujung grid hanya boleh dilaporkan sebagai *terbaik di antara kandidat yang diuji*, bukan optimum global. Meskipun demikian, laju kenaikan sudah melandai (+0,0017 dari 80 ke 100) dan tetap di bawah EASE (`0,2817` internal / `0,3722` uji luar).
3. **Bukti proyek**: `hasil/eksperimen/phase03/itemknn_neighbor_validation.png` dan `docs/eksperimen-phase03.md`.
4. **Pertanyaan lanjutan**: Apa dampaknya jika `N` diperbesar sampai seluruh 1.663 film?
5. **Jawaban keliru yang harus dihindari**: Menyatakan "N = 100 terbukti secara global paling optimal untuk Item-KNN".

### Q18. Bagaimana Item-KNN menangani item bernorma nol dan pengguna yang semua skor kandidatnya nol?
1. **Jawaban lisan singkat**: Jika suatu film tidak punya rating positif di data latih (norma nol), kemiripan kosinusnya disetel eksplisit menjadi `0,0` tanpa pembagian nol (`NaN`). Jika pengguna punya riwayat positif namun seluruh kandidat belum dinilai berskor `0,0`, urutan diputus secara deterministik menurut `movie_id` kanonik menaik.
2. **Penjelasan teknis**: `compute_item_cosine_similarity` menggunakan `np.divide(..., where=denom > 0.0)` dan memeriksa `np.all(np.isfinite(...))`. Untuk pengguna tanpa rating positif latih sama sekali (*cold-start*), dipakai fallback `MostPopular`. Pada seluruh 4.704 pasangan uji MovieLens 100K, kasus skor nol penuh tercatat `0` pasangan.
3. **Bukti proyek**: `tests/test_item_knn.py::test_unseen_filtering_and_all_zero_score_deterministic_tie_break` dan `hasil/eksperimen/phase02/experiment_validation.json`.
4. **Pertanyaan lanjutan**: Mengapa tidak otomatis fallback ke MostPopular saat skor semua nol padahal pengguna punya rating positif?
5. **Jawaban keliru yang harus dihindari**: Membiarkan `NaN` dari `0/0` masuk ke proses pengurutan.

---

## Bagian IV — Metrik Evaluasi (Pertanyaan 19–25)

### Q19. Apa perbedaan mendasar antara Hit Rate@10 dan akurasi klasifikasi (overall accuracy)?
1. **Jawaban lisan singkat**: `Hit Rate@10` (`86,27%` pada baseline `λ = 100`) adalah metrik tingkat pengguna yang hanya mengukur proporsi pengguna yang menerima **minimal satu** film relevan di dalam 10 rekomendasi teratas, bukan proporsi total prediksi benar. Oleh karena itu, Hit Rate tidak boleh disebut akurasi keseluruhan.
2. **Penjelasan teknis**: Seorang pengguna dengan 1 hit dari 10 rekomendasi mendapat `Hit Rate@10 = 1,0`, sama dengan pengguna yang mendapat 8 hit. Untuk mengetahui proporsi film relevan di tingkat daftar rekomendasi, kita melihat `Precision@10` (`25,72%`, ~2,57 film relevan dari 10).
3. **Bukti proyek**: Dijelaskan eksplisit di tab `Evaluasi` UI web, `docs/reproduksi.md`, dan Bab V laporan akhir.
4. **Pertanyaan lanjutan**: Kapan Hit Rate lebih berguna dibanding Precision?
5. **Jawaban keliru yang harus dihindari**: Mengatakan "akurasi sistem rekomendasi LAYAR adalah 86,27%".

### Q20. Mengapa nDCG@10 dipilih sebagai metrik seleksi utama dibanding Precision@10 atau Hit Rate@10?
1. **Jawaban lisan singkat**: Karena `nDCG@10` memperhitungkan **posisi peringkat** film relevan melalui diskonto logaritmik `1 / log2(posisi + 1)`. Film relevan di peringkat #1 diberi bobot penuh `1,0`, sedangkan di peringkat #10 hanya `0,289`, sesuai pengalaman pengguna yang paling memperhatikan urutan teratas.
2. **Penjelasan teknis**: `Precision@10` dan `Recall@10` memperlakukan posisi #1 dan #10 secara setara, sedangkan `Hit Rate@10` mengabaikan jumlah dan posisi hit setelah hit pertama. Normalisasi oleh `IDCG@10` (posisi ideal `1..min(10, r)`) juga menjaga skala adil di antara pengguna dengan jumlah positif uji berbeda.
3. **Bukti proyek**: `ml/evaluate.py::compute_ranking_metrics` dan `ml/tuning.py` (`PRIMARY_SELECTION_METRIC = "ndcg"`).
4. **Pertanyaan lanjutan**: Apakah relevansi pada nDCG di proyek ini biner atau bertingkat?
5. **Jawaban keliru yang harus dihindari**: Menjawab bahwa nDCG memakai nilai bintang 1–5 sebagai gain (di proyek ini relevansi biner `{0, 1}` dengan ambang `≥ 4`).

### Q21. Mengapa K = 10 digunakan sebagai panjang daftar evaluasi utama?
1. **Jawaban lisan singkat**: `K = 10` merupakan standar luas pada evaluasi Top-N sistem rekomendasi dan sesuai dengan panjang daftar bawaan aplikasi LAYAR (10 film per layar). Selain itu, Fase 02 turut memverifikasi konsistensi hasil pada `K = 5` dan `K = 20`.
2. **Penjelasan teknis**: Daftar 10 film cukup pendek agar relevan dengan perhatian pengguna di satu tampilan, namun cukup panjang untuk membedakan kualitas peringkat secara stabil antar model.
3. **Bukti proyek**: `ml/config.py` (`EVAL_TOP_K = 10`, `DEFAULT_LIMIT = 10`) dan `hasil/eksperimen/phase02/metrics_summary.csv`.
4. **Pertanyaan lanjutan**: Apakah pilihan 5/10/20 di halaman Temukan mengubah angka di tab Evaluasi?
5. **Jawaban keliru yang harus dihindari**: Mengira tab Evaluasi menghitung ulang metrik secara langsung sesuai tombol limit di halaman Temukan.

### Q22. Mengapa Recall@K dan Hit Rate@K selalu naik saat K membesar, sementara Precision@K turun?
1. **Jawaban lisan singkat**: Karena daftar `Top-5` adalah awalan dari `Top-10` dan `Top-10` adalah awalan dari `Top-20`, jumlah hit tidak pernah berkurang saat `K` naik sehingga `Recall = hits / r` dan `Hit Rate` naik monoton. Sebaliknya, `Precision = hits / K` turun karena penyebut `K` membesar lebih cepat dibanding tambahan hit di posisi bawah.
2. **Penjelasan teknis**: Pada EASE baseline (`λ = 100`), `Precision` turun dari `0,3210` (`K = 5`) → `0,2572` (`K = 10`) → `0,1935` (`K = 20`), sementara `Recall` naik dari `0,1895` → `0,2840` → `0,3983` dan `Hit Rate` naik dari `0,7728` → `0,8627` → `0,9281`.
3. **Bukti proyek**: `hasil/eksperimen/phase02/experiment_validation.json` (`28.224` cek monotonisitas lulus).
4. **Pertanyaan lanjutan**: Bagaimana dengan `nDCG@K`? Apakah selalu turun atau selalu naik?
5. **Jawaban keliru yang harus dihindari**: Mengasumsikan `nDCG@K` pasti turun monoton seperti `Precision@K`.

### Q23. Mengapa rata-rata nDCG@K pada ketiga algoritma sedikit turun di K = 10 lalu naik kembali di K = 20?
1. **Jawaban lisan singkat**: Karena `IDCG@K` berhenti membesar begitu `K` melampaui jumlah film positif uji seorang pengguna (`min(K, r)`). Dari `K = 5` ke `K = 10`, banyak pengguna memiliki `r > 5` sehingga penyebut `IDCG` masih naik, sedangkan dari `K = 10` ke `K = 20`, banyak pengguna sudah mencapai plafon `IDCG(r)` sehingga hit tambahan di posisi 11–20 menaikkan `DCG` tanpa menaikkan penyebut.
2. **Penjelasan teknis**: Pola non-monoton ini teramati konsisten di ketiga model: EASE (`0,3732` → `0,3644` → `0,3764`), Item-KNN (`0,3296` → `0,3230` → `0,3385`), dan MostPopular (`0,1814` → `0,1759` → `0,1890`).
3. **Bukti proyek**: `hasil/eksperimen/phase02/ndcg_comparison.png` dan `docs/eksperimen-phase02.md`.
4. **Pertanyaan lanjutan**: Apakah pola ini menunjukkan bug pada perhitungan nDCG?
5. **Jawaban keliru yang harus dihindari**: Menjawab bahwa itu "kesalahan numerik" atau memanipulasi grafik.

### Q24. Mengapa pada analisis panjang riwayat, pengguna aktif (50+) memiliki Precision tinggi (44,76%) tetapi Recall rendah (19,48%)?
1. **Jawaban lisan singkat**: Pengguna dengan riwayat positif latih `50+` juga memiliki jauh lebih banyak film positif di data uji, sehingga 10 rekomendasi lebih mudah mencocokkan banyak judul (`Precision` naik ke `44,76%`), tetapi daftar berkapasitas 10 film secara matematis hanya bisa mencakup sebagian kecil dari puluhan film positif uji mereka (`Recall` turun ke `19,48%`).
2. **Penjelasan teknis**: Jika seorang pengguna punya 40 film positif uji, batas atas teoretis `Recall@10` hanyalah `10 / 40 = 25%` bahkan bila seluruh 10 rekomendasi tepat. Sebaliknya, pada kelompok `0–19`, `Recall@10` mencapai `38,22%` meski rata-rata hit hanya ~1,11 film. Total seluruh tiga kelompok adalah 4.704 pasangan pengguna–fold (`1.586 + 1.531 + 1.587`), bukan 4.704 pengguna unik.
3. **Bukti proyek**: `hasil/ringkasan.json` (`history_buckets`: `0-19`, `20-49`, `50+`) dan `hasil/pengaruh_panjang_riwayat.png`.
4. **Pertanyaan lanjutan**: Apakah ini membuktikan pengguna baru lebih mudah direkomendasikan?
5. **Jawaban keliru yang harus dihindari**: Menyimpulkan pengguna `0–19` mendapat kualitas rekomendasi lebih baik hanya karena Recall-nya lebih tinggi, atau menyebut 4.704 pasangan pengguna–fold sebagai 4.704 pengguna unik.

### Q25. Mengapa simpangan baku dihitung menggunakan ddof = 1 dan apakah selisih antar-model dapat diklaim signifikan secara statistik?
1. **Jawaban lisan singkat**: `ddof = 1` adalah simpangan baku sampel tak-bias untuk 5 nilai fold. Namun kami **tidak mengklaim signifikansi statistik formal** karena 5 fold validasi silang memiliki data latih yang saling tumpang tindih (*overlapping*) dan belum dilakukan uji hipotesis berpasangan yang sesuai.
2. **Penjelasan teknis**: Pada `ml/evaluate.py`, `ml/experiments.py`, dan `ml/tuning.py`, agregasi lintas fold memakai rata-rata aritmetika tanpa bobot dari 5 fold dan `np.std(vals, ddof=1)`. Seluruh perbandingan dilaporkan secara deskriptif (rata-rata ± SD, selisih absolut & relatif).
3. **Bukti proyek**: `hasil/eksperimen/phase03/comparison_summary.csv` dan catatan keterbatasan pada `docs/eksperimen-phase03.md`.
4. **Pertanyaan lanjutan**: Uji statistik apa yang lebih tepat bila ingin menguji signifikansi?
5. **Jawaban keliru yang harus dihindari**: Menyebut "berbeda signifikan secara statistik (p < 0,05)" tanpa pernah menghitung p-value yang valid.

---

## Bagian V — Nested Cross-Validation & Pemilihan Model (Pertanyaan 26–30)

### Q26. Mengapa Nested Cross-Validation (5×3) diperlukan untuk mengevaluasi penyetelan hiperparameter?
1. **Jawaban lisan singkat**: Jika kita menyetel `λ` atau `N` langsung pada 5 fold uji luar lalu melaporkan skor terbaiknya, evaluasi menjadi bias optimistis karena data uji ikut memengaruhi pemilihan model. *Nested CV* memisahkan seleksi parameter di 3 fold internal dari pengukuran akhir di 5 fold uji luar.
2. **Penjelasan teknis**: Pada setiap fold luar `f`, hanya `outer_train` (~80% data) yang dibagi menjadi 3 fold internal (`seed = 42 + f`). Parameter terbaik dari rata-rata `nDCG@10` internal dilatih ulang pada seluruh `outer_train`, lalu dievaluasi sekali pada `outer_test` yang tidak tersentuh.
3. **Bukti proyek**: `ml/tuning.py` (90 evaluasi internal EASE + 90 evaluasi internal Item-KNN + 5 evaluasi luar).
4. **Pertanyaan lanjutan**: Mengapa bukan sekadar *train/validation/test split* tunggal?
5. **Jawaban keliru yang harus dihindari**: Memilih `λ` terbaik dari rata-rata skor uji luar lalu melaporkannya sebagai hasil generalisasi tak bias.

### Q27. Mengapa Nested CV Fase 03 memilih λ = 500, sedangkan seleksi model akhir Fase 04 memilih λ = 200?
1. **Jawaban lisan singkat**: Keduanya berasal dari dua protokol validasi yang berbeda dan harus dipisahkan. Pada Nested CV 5×3 (Fase 03), 3-fold internal memilih `λ = 500` di 5/5 fold luar (rata-rata uji luar `nDCG@10 = 0,3722`, `Hit Rate@10 = 0,8710`). Pada seleksi model akhir (Fase 04), 5-fold CV atas seluruh data pengembangan dengan `seed = 142` memilih `λ = 200` (`nDCG@10 = 0,3733`), yang unggul tipis sekitar `0,0019` (`+0,001927`) di atas `λ = 500` (`0,3714`).
2. **Penjelasan teknis**: Antara kedua protokol tersebut, ukuran data latih per model (~53% vs ~80%), komposisi partisi fold, dan seed acak (`42 + f` vs `142`) berubah secara bersamaan. Karena ketiga faktor berubah sekaligus, kedua protokol tersebut **tidak membuktikan penyebab kausal** tunggal mengapa nilai terpilih bergeser dari `500` ke `200`. Selain itu, skor `0,3733` adalah skor seleksi CV internal, bukan skor uji independen model final 100% data.
3. **Bukti proyek**: `hasil/eksperimen/phase03/selected_parameters.csv` (`λ = 500` di 5/5 fold) dan `hasil/eksperimen/phase04/final_model_selection.json` (`λ = 200`: `0,37330986`; `λ = 500`: `0,37138274`; selisih `+0,00192713`).
4. **Pertanyaan lanjutan**: Lalu model mana yang dipakai saat demo lokal?
5. **Jawaban keliru yang harus dihindari**: Mengklaim bahwa perubahan dari `500` ke `200` terbukti semata-mata disebabkan oleh ukuran data latih, atau memaksa hasil CV data penuh menjadi `λ = 500`.

### Q28. Mengapa model demo dapat berbeda konfigurasi dan jumlah data latihnya dari model evaluasi?
1. **Jawaban lisan singkat**: Model evaluasi dilatih pada ~80% data per fold untuk mengukur kinerja secara jujur tanpa kebocoran. Setelah evaluasi selesai, model demo dilatih pada 100% data bersih (`99.684` rating) agar pengguna aktif memperoleh rekomendasi dari seluruh riwayatnya. Skor evaluasi 5-fold adalah estimasi metode, bukan skor uji langsung model 100% data.
2. **Penjelasan teknis**: LAYAR mempertahankan artefak baseline historis (`ml/artifacts/`, `λ = 100`) sebagai default yang cocok 100% dengan laporan acuan, serta menyediakan artefak model akhir terisolasi (`ml/artifacts/final/`, `λ = 200`) yang dapat dipilih eksplisit via variabel lingkungan `LAYAR_ARTIFACTS_DIR`.
3. **Bukti proyek**: `ml/train.py`, `ml/select_final_model.py`, dan label dinamis `λ` pada `/health`, modal penjelasan, footer, dan tab Evaluasi UI web.
4. **Pertanyaan lanjutan**: Apakah skor Nested CV (`0,3722`) atau skor seleksi final (`0,3733`) boleh diklaim sebagai skor uji model demo 100% data?
5. **Jawaban keliru yang harus dihindari**: Menyamakan skor validasi silang dengan skor uji langsung model yang dilatih pada 100% data.

### Q29. Bagaimana aturan pemutusan seri (tie-breaking) dalam pemilihan hiperparameter?
1. **Jawaban lisan singkat**: Jika dua kandidat memiliki rata-rata `nDCG@10` internal yang sama dalam toleransi numerik `1e-12`, sistem memilih nilai hiperparameter yang lebih kecil secara deterministik.
2. **Penjelasan teknis**: `select_best_candidate` pada `ml/tuning.py` mengambil seluruh kandidat dengan `score >= max_score - 1e-12` lalu memilih `min(eligible)`. Aturan ini mencegah pemilihan acak akibat derau *floating-point*.
3. **Bukti proyek**: Diuji pada `tests/test_tuning.py::test_parameter_selection_and_deterministic_tie_breaking`.
4. **Pertanyaan lanjutan**: Apakah terjadi seri dalam eksperimen MovieLens 100K sebenarnya?
5. **Jawaban keliru yang harus dihindari**: Memutus seri secara acak atau bergantung pada urutan *dictionary*.

### Q30. Mengapa hasil eksperimen historis (Fase 01 & Fase 02) harus dipertahankan dan tidak ditimpa?
1. **Jawaban lisan singkat**: Agar seluruh klaim reproduksi terhadap laporan acuan (`λ = 100`, `0,2572 / 0,2840 / 0,3644 / 0,8627`) tetap dapat diaudit ulang kapan saja, dan setiap eksperimen lanjutan diuji regresi terhadap baseline yang sama dengan selisih `0,0`.
2. **Penjelasan teknis**: Pemisahan direktori `hasil/` (Fase 01), `hasil/eksperimen/phase02/`, `hasil/eksperimen/phase03/`, dan `hasil/eksperimen/phase04/` mencegah *regression drift* dan menjaga jejak audit ilmiah.
3. **Bukti proyek**: `baseline_regression.json` pada Fase 02 dan Fase 03 keduanya membuktikan `delta_mean = 0,0` dan `delta_std = 0,0`.
4. **Pertanyaan lanjutan**: Apa yang dilakukan jika suatu perubahan kode menyebabkan selisih dengan baseline?
5. **Jawaban keliru yang harus dihindari**: Menimpa `hasil/ringkasan.json` dengan hasil tuning `λ = 500` agar angka terlihat lebih tinggi.

---

## Bagian VI — Pencegahan Kebocoran Data (Pertanyaan 31–34)

### Q31. Bagaimana proyek ini membuktikan tidak ada kebocoran data antara data latih dan uji?
1. **Jawaban lisan singkat**: Selain assertion di setiap fold yang memastikan train dan test saling lepas serta item uji tidak masuk `seen_train`, kami menjalankan uji mutasi khusus: seluruh rating pada `outer_test` dibalik nilainya sementara fold dibekukan, dan sistem terbukti menghasilkan hiperparameter dan skor internal yang 100% identik.
2. **Penjelasan teknis**: Pada `ml/evaluate.py`, `ml/experiments.py`, dan `ml/tuning.py`, `X_train`, `seen_train`, `B`, `S`/`W`, dan `MostPopular` selalu dibangun ulang dari nol di dalam setiap fold.
3. **Bukti proyek**: `tests/test_tuning.py::test_outer_test_rating_mutation_does_not_affect_inner_selection` dan `hasil/eksperimen/phase03/leakage_validation.json`.
4. **Pertanyaan lanjutan**: Apa jenis kebocoran paling umum pada evaluasi sistem rekomendasi?
5. **Jawaban keliru yang harus dihindari**: Menghitung `Seen` atau `MostPopular` dari seluruh 99.684 rating sebelum membagi fold.

### Q32. Mengapa pada eksperimen sensitivitas ambang (≥ 3, ≥ 4, ≥ 5), keanggotaan 5 fold luar tidak boleh dibuat ulang?
1. **Jawaban lisan singkat**: Jika fold dibagi ulang dengan ambang baru, pasangan pengguna–film di tiap fold berubah sehingga perbedaan metrik tercampur oleh variasi partisi. Membekukan 5 fold luar memastikan hanya definisi relevansi (`X` dan label uji) yang berubah sementara pasangan interaksi tetap identik.
2. **Penjelasan teknis**: `ml/tuning.py` memakai `outer_folds` yang sudah diverifikasi hash SHA-256 `b88eb633...` dan hanya memanggil `build_interaction_matrices(..., positive_threshold=t)` untuk `t ∈ {3, 4, 5}`, sambil memverifikasi `np.array_equal(seen_t, seen_out_train)`.
3. **Bukti proyek**: `hasil/eksperimen/phase03/outer_fold_validation.json` dan `ml/tuning.py`.
4. **Pertanyaan lanjutan**: Mengapa kami juga membuat Analisis B (irisan pengguna)?
5. **Jawaban keliru yang harus dihindari**: Memanggil ulang `create_stratified_user_folds(..., positive_threshold=t)` untuk setiap ambang.

### Q33. Mengapa Analisis B (irisan pengguna umum) penting dalam sensitivitas ambang rating?
1. **Jawaban lisan singkat**: Saat ambang dinaikkan ke `≥ 5`, sebanyak 666 pasangan pengguna–fold tersisih karena tidak punya rating bintang 5 di data uji, sehingga populasi evaluasi menyusut dari 940,8 menjadi 809,8 pengguna/fold. Analisis B mengunci populasi yang sama persis (`809,8` pengguna/fold) di ketiga ambang agar perubahan metrik dapat dipisahkan dari efek pergeseran populasi.
2. **Penjelasan teknis**: Pada ambang `≥ 4`, membatasi populasi ke irisan `809,8` pengguna menaikkan `nDCG@10` EASE dari `0,3644` (Analisis A) ke `0,3781` (Analisis B) karena pengguna yang tersisa cenderung lebih aktif atau lebih sering memberi bintang 5.
3. **Bukti proyek**: `hasil/eksperimen/phase03/threshold_common_users.csv` vs `hasil/eksperimen/phase03/threshold_sensitivity.csv`.
4. **Pertanyaan lanjutan**: Apakah Analisis B menghilangkan masalah perubahan definisi relevansi?
5. **Jawaban keliru yang harus dihindari**: Membandingkan skor ambang `≥ 3` dan `≥ 5` tanpa melaporkan perbedaan jumlah pengguna yang dievaluasi.

### Q34. Mengapa tidak menggunakan negative sampling (misal 100 item acak) saat evaluasi?
1. **Jawaban lisan singkat**: *Negative sampling* hanya mengurutkan kandidat dari sebagian kecil katalog acak sehingga skor tampak lebih tinggi namun tidak mencerminkan tugas nyata menyaring seluruh katalog. LAYAR mengevaluasi **seluruh katalog** di luar film yang pernah dinilai di data latih (~1.500+ kandidat per pengguna).
2. **Penjelasan teknis**: Evaluasi *full-catalog ranking* menjamin keadilan penuh antara EASE, Item-KNN, dan MostPopular serta menghindari bias pemilihan sampel negatif.
3. **Bukti proyek**: `hasil/eksperimen/phase02/experiment_config.json` (`negative_sampling: false`) dan `rank_candidates` di `ml/model.py`.
4. **Pertanyaan lanjutan**: Apakah *full-catalog ranking* jauh lebih lambat?
5. **Jawaban keliru yang harus dihindari**: Mengklaim *negative sampling* memberikan hasil yang setara dengan *full-catalog ranking*.

---

## Bagian VII — Implementasi & Rekayasa Sistem (Pertanyaan 35–37)

### Q35. Bagaimana keamanan serialisasi artefak model dijamin di LAYAR?
1. **Jawaban lisan singkat**: LAYAR melarang penggunaan `pickle` (`allow_pickle=False` ditegakkan ketat). Artefak disimpan dalam format NumPy `.npz` + `movies_catalog.json` + `manifest.json` yang memvalidasi hash SHA-256 berkas, hash urutan `user_ids`/`item_ids`, dimensi array, versi skema, dan diagonal nol matriks `B` sebelum dimuat API.
2. **Penjelasan teknis**: `ml/artifacts.py::load_artifacts` menolak artefak yang korup atau dimodifikasi dengan `ArtifactValidationError`, sehingga API tidak pernah menyajikan prediksi dari matriks yang tidak sinkron dengan pemetaan ID.
3. **Bukti proyek**: `tests/test_data_and_model.py::test_artifact_manifest_save_load_and_tamper_rejection`.
4. **Pertanyaan lanjutan**: Apakah model dilatih ulang setiap kali ada HTTP request?
5. **Jawaban keliru yang harus dihindari**: Menyimpan model dengan `pickle.dump` tanpa verifikasi integritas.

### Q36. Bagaimana aplikasi web memastikan respons lama tidak menimpa hasil saat pengguna cepat mengganti ID?
1. **Jawaban lisan singkat**: Komponen `LayarApp.tsx` menggunakan kombinasi `AbortController` dan penghitung urutan permintaan (`recRequestSeqRef`). Jika pengguna mengganti ID sebelum respons lama tiba, permintaan lama dibatalkan atau diabaikan sehingga hasil yang tampil selalu milik ID terakhir yang dipilih.
2. **Penjelasan teknis**: Saat ID tidak valid (misal `9999`) dimasukkan, state data lama langsung dibersihkan (`setData(null)`) sehingga tidak ada rekomendasi pengguna sebelumnya yang tertinggal bersama pesan error. Selain itu, label `λ` aktif tidak pernah ditebak dari default ketika metadata belum dimuat atau gagal diambil.
3. **Bukti proyek**: Diuji otomatis pada `apps/web/src/components/__tests__/LayarApp.test.tsx` dan `apps/web/src/components/__tests__/ModelMetadata.test.tsx`.
4. **Pertanyaan lanjutan**: Bagaimana aksesibilitas dialog penjelasan rekomendasi?
5. **Jawaban keliru yang harus dihindari**: Hanya mengandalkan `setState` biasa tanpa *request sequence* atau *abort*, atau menebak `λ = 100` ketika `/health` gagal.

### Q37. Bagaimana arsitektur mendukung mode lokal offline sekaligus integrasi opsional Supabase dan TMDB?
1. **Jawaban lisan singkat**: Backend memakai pola adapter eksplisit melalui variabel lingkungan `LAYAR_DATA_MODE=local` (bawaan, 100% offline) atau `LAYAR_DATA_MODE=supabase` (PostgreSQL 9 tabel + RLS). Metadata TMDB bersifat opsional murni untuk visual poster/sinopsis; jika tidak ada, UI memakai kartu tipografi monokrom bawaan.
2. **Penjelasan teknis**: Baik `LocalDataStore` maupun `SupabaseDataStore` memanggil fungsi scoring `ml.model` yang sama sehingga hasil rekomendasi dan penjelasan identik pada kedua mode.
3. **Bukti proyek**: `apps/api/store.py`, `apps/api/supabase_store.py`, `supabase/migrations/0001_init_layar.sql`, dan `tests/test_integrations.py`.
4. **Pertanyaan lanjutan**: Apa yang terjadi jika `LAYAR_DATA_MODE=supabase` dipilih tetapi kredensial tidak disetel?
5. **Jawaban keliru yang harus dihindari**: Melakukan fallback diam-diam ke data palsu saat mode Supabase gagal.

---

## Bagian VIII — Keterbatasan & Pengembangan Lanjutan (Pertanyaan 38–40)

### Q38. Bagaimana sistem menangani pengguna tanpa rating positif (cold-start parsial) vs pengguna benar-benar baru?
1. **Jawaban lisan singkat**: Untuk pengguna valid di MovieLens yang sudah menilai film tetapi belum punya rating 4–5 (contoh: ID `685` dengan 20 film dinilai dan 0 positif), sistem memakai fallback `MostPopular` sambil tetap menyaring 20 film yang sudah dinilai. Untuk pengguna baru di luar ID 1–943, aplikasi menampilkan pesan validasi jujur karena tidak ada mekanisme input rating baru.
2. **Penjelasan teknis**: Karena EASE berbasis `X[u] @ B`, baris `X[u]` yang seluruhnya nol menghasilkan skor nol seragam sehingga tidak memberi sinyal personalisasi; fallback `MostPopular` dengan label transparan mencegah klaim personalisasi palsu.
3. **Bukti proyek**: `docs/release-04b/screenshots/05-fallback-user-685.png` dan `docs/release-04b/screenshots/06-invalid-user-9999.png`.
4. **Pertanyaan lanjutan**: Bagaimana cara memperluas LAYAR agar mendukung pengguna baru secara interaktif?
5. **Jawaban keliru yang harus dihindari**: Mengklaim EASE bisa langsung mempersonalisasi pengguna baru tanpa riwayat rating sama sekali.

### Q39. Mengapa evaluasi 5-fold acak belum cukup untuk menjamin kinerja prediksi masa depan?
1. **Jawaban lisan singkat**: Pembagian acak per pengguna dapat menempatkan interaksi masa lalu di data uji dan interaksi yang lebih baru di data latih. Evaluasi ini mengukur kemampuan merekonstruksi selera yang disembunyikan, belum mengukur prediksi kronologis (*temporal split*) terhadap film yang baru dirilis di masa depan.
2. **Penjelasan teknis**: Selain itu, karena hasil 5 fold luar baseline sudah diamati pada fase awal, evaluasi lanjutan pada dataset terpisah atau partisi berbasis `timestamp` (*global/per-user temporal split*) diperlukan untuk mengukur generalisasi temporal yang sesungguhnya.
3. **Bukti proyek**: Tercatat di `docs/eksperimen-phase03.md` dan Bab V laporan akhir.
4. **Pertanyaan lanjutan**: Apa tantangan jika kita menggunakan *temporal split* pada MovieLens 100K?
5. **Jawaban keliru yang harus dihindari**: Mengklaim hasil 5-fold acak membuktikan akurasi prediksi bulan depan.

### Q40. Apa keterbatasan skalabilitas EASE dan saran pengembangan lanjutan yang paling realistis?
1. **Jawaban lisan singkat**: EASE membentuk matriks Gram `item × item` dengan kebutuhan memori kuadratik `O(M²)` dan kompleksitas inversi kubik `O(M³)`. Untuk `1.663` film MovieLens 100K prosesnya sangat cepat (~0,30 detik/fold, ~22,12 MB per matriks `float64`), tetapi untuk katalog puluhan ribu atau jutaan item diperlukan pendekatan aproksimasi atau *two-stage retrieval*. Pengembangan lanjutan yang realistis meliputi evaluasi *temporal split*, uji signifikansi statistik berpasangan, dan ekspansi grid Item-KNN di atas `N = 100`.
2. **Penjelasan teknis**: Satu matriks padat `float64` (8 byte per elemen) berukuran `M × M` membutuhkan `M² × 8` byte. Untuk `M = 1.663`, ukurannya `1.663² × 8 = 22.124.552 byte ≈ 22,12 MB` (`~21,10 MiB`). Jika katalog tumbuh `10×` menjadi `M = 16.630`, kebutuhan memori per matriks padat naik kuadratik `100×` menjadi `16.630² × 8 ≈ 2,21 GB` (`~2,06 GiB`), sementara operasi inversi `O(M³)` naik sekitar `1.000×`.
3. **Bukti proyek**: `hasil/eksperimen/phase03/runtime_summary.json` (`~0,30` detik per fit EASE di AMD Ryzen 5 5600U).
4. **Pertanyaan lanjutan**: Berapa memori yang dibutuhkan satu matriks `B` (`float64`) jika jumlah film naik 10 kali lipat menjadi 16.630? (Jawab: `100×` lebih besar, sekitar `2,21 GB` untuk satu matriks padat `B` saja, belum termasuk matriks sementara `G` dan `P`.)
5. **Jawaban keliru yang harus dihindari**: Mengklaim EASE langsung berskala linear `O(M)` untuk jutaan item tanpa modifikasi.
