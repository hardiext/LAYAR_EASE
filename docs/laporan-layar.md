# LAYAR — Laporan Kelompok Sistem Pemberi Rekomendasi (EASE pada MovieLens 100K)

> **STATUS DOKUMEN: DRAF** — Nomor kelompok dan daftar anggota 02–dst belum dikonfirmasi. Seluruh angka eksperimen, potongan kode, tangkapan layar UI, dan perintah reproduksi pada dokumen ini sudah diverifikasi terhadap implementasi aktual di repositori.

---

## Sampul & Identitas Kelompok

- **Judul**: LAYAR — Rekomendasi Film dengan EASE (*Model-Based Collaborative Filtering* pada Dataset MovieLens 100K)
- **Mata Kuliah**: Sistem Pemberi Rekomendasi (Tugas Kelompok CLO 2)
- **Institusi**: Universitas Telkom — Program Studi S1 Informatika, Kampus Purwokerto
- **Kelompok**: `[DRAF — ISI NOMOR KELOMPOK]`
- **Repositori Kode Sumber**: https://github.com/hardiext/LAYAR_EASE
- **Revisi Dasar Teruji**: `75f5b169e22f33bc4c2acf6cb5826ca26128ec87` (audit & verifikasi Fase 01 pada branch lokal `cholid/layar-review`)

| No | Nama Anggota | NIM | Status |
| --- | --- | --- | --- |
| 01 | Cholid Afiddrus Wijayanto | 103112430012 | Terkonfirmasi (`Laporan_Layar_EASE.pdf`) |
| 02 | `[DRAF — ISI NAMA ANGGOTA]` | `[DRAF — ISI NIM]` | Menunggu konfirmasi |
| 03 | `[DRAF — ISI NAMA ANGGOTA]` | `[DRAF — ISI NIM]` | Menunggu konfirmasi |

> **Pengingat sebelum pengumpulan**: Cholid perlu memeriksa bahwa akun dosen (`yesy.diah@ittelkom-pwt.ac.id`) sudah memiliki akses baca ke repositori sebelum tautan dan PDF diunggah ke LMS.

---

## 1. Tujuan dan Data MovieLens 100K

LAYAR menyusun daftar rekomendasi film yang belum pernah dinilai oleh pengguna aktif berdasarkan pola kesukaan antarfilm dari seluruh pengguna. Pengujian menjawab pertanyaan apakah *model-based collaborative filtering* menggunakan **EASE** (*Embarrassingly Shallow Autoencoders*, Steck 2019) menemukan lebih banyak film yang disukai pengguna dibanding baseline popularitas (**MostPopular**) pada kandidat yang identik.

### Pembersihan dan Deduplikasi Data (`ml/data.py`)

Dataset MovieLens 100K dari GroupLens memuat `100.000` rating (skala 1–5) dari `943` pengguna untuk `1.682` ID film (`u.data`, `u.item`, `u.genre`). Tahapan pembersihan bersifat deterministik:

1. **Hapus judul `unknown`**: Film dengan judul `unknown` (ID `267`, `9` rating) dikeluarkan → tersisa `99.991` rating.
2. **Gabungkan `(judul, tahun)` identik**: Tanpa *fuzzy matching*, `18` kelompok judul-tahun identik digabungkan ke satu ID kanonik = `min(item_id)` asli. Bila pengguna yang sama menilai film kanonik tersebut lebih dari sekali, sistem mempertahankan `timestamp` terbaru; bila seri, dipilih `original_item_id` terkecil (`307` rating berulang dihapus) → tersisa `99.684` interaksi bersih dan `1.663` film kanonik.
3. **Matriks interaksi terpisah**:
   - Matriks `X` (`float64`, ukuran `943 × 1.663`) bernilai `1.0` untuk rating `4–5` (`55.198` positif, `55,37%`) dan `0.0` untuk lainnya.
   - Matriks `Seen` (`bool`, ukuran `943 × 1.663`) menandai seluruh rating `1–5` (`99.684` interaksi, *sparsity* `93,64%`) agar film yang pernah diberi rating rendah (`1–3`) tetap tersaring dari rekomendasi.

| Tahap Pembersihan | Perubahan | Sisa Rating |
| --- | --- | ---: |
| Baca seluruh rating (`u.data`) | Data awal (`943` pengguna, `1.682` ID film) | 100.000 |
| Keluarkan film berjudul `unknown` | `9` rating dihapus (ID `267`) | 99.991 |
| Gabungkan `(judul, tahun)` identik | `307` rating berulang dihapus (`18` grup) | 99.684 |

Distribusi rating bersih: Rating 1 = `6.083`, Rating 2 = `11.337`, Rating 3 = `27.066`, Rating 4 = `34.058` (Positif), Rating 5 = `21.140` (Positif).

---

## 2. Metode EASE dan Dekomposisi Alasan Rekomendasi

EASE mempelajari matriks bobot antarfilm `B` berukuran `1.663 × 1.663` dengan meminimalkan kesalahan rekonstruksi terregularisasi:

$$\min_{B} \|X - XB\|_F^2 + \lambda \|B\|_F^2 \quad \text{dengan} \quad \operatorname{diag}(B) = 0$$

Solusi bentuk tertutupnya adalah $P = (X^\top X + \lambda I)^{-1}$ dan $B_{ij} = -P_{ij} / P_{jj}$ untuk $i \neq j$, dengan $\lambda = 100{,}0$ tetap pada seluruh fold. Genre, tahun rilis, metadata TMDB, dan demografi pengguna tidak pernah dipakai sebagai fitur model.

### Implementasi Aktual `fit_ease` (`ml/model.py`)

```python
def fit_ease(X: np.ndarray, reg: float = LAMBDA_REG) -> np.ndarray:
    """Fit EASE item-item weight matrix B using float64 linear solve."""
    if reg <= 0:
        raise ValueError(f"Regularization parameter reg must be > 0, got {reg}.")
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D interaction matrix X, got shape {X_arr.shape}.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Interaction matrix X contains NaN or infinite values.")

    n_items = X_arr.shape[1]
    if n_items == 0:
        return np.zeros((0, 0), dtype=np.float64)

    G = X_arr.T @ X_arr
    identity = np.eye(n_items, dtype=np.float64)
    P = np.linalg.solve(G + float(reg) * identity, identity)
    diag_P = np.diag(P)
    if np.any(diag_P == 0.0):
        raise ValueError("Zero diagonal entry encountered in precision matrix P.")

    B = -P / diag_P[None, :]
    np.fill_diagonal(B, 0.0)
    return B
```

- **Mengapa `np.linalg.solve`**: Alih-alih menghitung invers matriks secara eksplisit (`np.linalg.inv`), `fit_ease` menyelesaikan sistem persamaan linear $(G + \lambda I) P = I$ dalam presisi `float64` yang lebih stabil secara numerik dan konsisten di lintas platform.
- **Mengapa diagonal `B` nol**: Memastikan sebuah film tidak dapat memprediksi dirinya sendiri (*trivial identity solution*).
- **Peringkat & tie-break**: Skor mentah pengguna $u$ dihitung melalui $\text{scores} = X[u] \cdot B$. Seluruh film pada `Seen[u]` (rating 1–5) disaring sebelum pengurutan. Kandidat diurutkan berdasarkan skor menurun tanpa pembulatan terlebih dahulu, lalu `movie_id` kanonik menaik saat seri. Skor EASE berguna untuk pengurutan dan **bukan probabilitas**.
- **Kontribusi bertanda (*signed contributions*)**: Untuk film target $j$, kontribusi tiap film $i$ dalam riwayat positif pengguna $u$ adalah $c_{ij} = X[u, i] \cdot B[i, j]$. Jumlah seluruh kontribusi bertanda (positif + negatif) sama dengan skor mentah EASE hingga toleransi numerik (`1e-10`). Panel *"Kenapa film ini?"* menampilkan maksimal 3 kontribusi positif terbesar beserta ringkasan jumlah kontribusi positif dan negatif.
- **Fallback pengguna tanpa rating positif**: Jika pengguna valid tidak memiliki rating 4–5 (contoh: ID `685` dengan 20 film dinilai dan 0 positif), sistem memakai **MostPopular** (jumlah pengguna unik dengan rating 4–5), tetap menyaring seluruh `Seen[u]`, dan melabeli daftar secara jujur sebagai *"Berdasarkan popularitas"*.

---

## 3. Antarmuka Aplikasi Web LAYAR (Midnight Monochrome)

Aplikasi web dibangun dengan **Next.js App Router**, **TypeScript strict**, **Tailwind CSS**, **Motion**, **Lucide React**, dan **Recharts**, terhubung ke backend **FastAPI** (`http://127.0.0.1:8000`) melalui kontrak JSON bertipe. Antarmuka menyediakan 4 tab utama: **Temukan**, **Riwayat**, **Profil Selera**, dan **Evaluasi**.

- **Temukan**: Input ID pengguna (`1–943`), pilihan jumlah film (`5`, `10`, `20`), tombol cepat contoh ID aktual (`1`, `42`, `685`, `943`), rekomendasi utama peringkat #1 sebagai *hero*, serta rak film horizontal untuk sisa peringkat tanpa duplikasi.
- **Alasan Rekomendasi (*Kenapa film ini?*)**: Dialog interaktif (dapat ditutup dengan `Esc` dan mengembalikan fokus ke tombol pemicu) yang menampilkan skor EASE, maksimal 3 film penyumbang positif terbesar, serta rincian total kontribusi positif vs negatif.
- **Riwayat & Profil Selera**: Menampilkan daftar rating historis pengguna dengan filter genre/rating serta ringkasan distribusi rating 1–5 dan dekade rilis yang sepenuhnya ditelusuri dari data aktual.
- **Evaluasi**: Membaca langsung `hasil/ringkasan.json` (tanpa angka yang ditanam di kode frontend) untuk menampilkan perbandingan EASE vs MostPopular, tabel 5 fold, dan analisis panjang riwayat.
- **Tampilan tanpa poster**: Jika cache metadata TMDB tidak tersedia (mode lokal murni), aplikasi otomatis menampilkan kartu poster tipografi monokrom berisi peringkat, tahun, genre utama, judul, dan ID MovieLens tanpa meminjam poster film lain.

![Halaman Temukan — Pengguna #1 (Schindler's List)](screenshots/02-desktop-user-1.png)

![Dialog Penjelasan Rekomendasi — Pengguna #42 (The Rock, kontributor utama A Time to Kill)](screenshots/04-desktop-explanation-user-42.png)

![Fallback Popularitas — Pengguna #685 (Star Wars, 501 pengguna)](screenshots/05-desktop-fallback-user-685.png)

![Tab Evaluasi 5-Fold Top-10](screenshots/06-desktop-evaluasi.png)

---

## 4. Rancangan Evaluasi 5-Fold dan Perbedaan Model Demo vs Evaluasi

### Validasi Silang 5-Fold (`ml/evaluate.py`)

Evaluasi memakai 5-fold khusus deterministik (`seed = 42`, `numpy.random.default_rng(42)`). Untuk setiap pengguna (urut `user_id` menaik), rating positif (4–5) dan non-positif (1–3) diurutkan stabil menurut `movie_id` menaik, diacak terpisah, lalu didistribusikan *round-robin* dengan *offset* global berlanjut. Setiap interaksi bersih menjadi data uji tepat satu kali.

Pada setiap putaran:
- `X_train`, `Seen_train`, matriks bobot `B_fold`, dan skor popularitas dibangun **hanya dari data latih fold tersebut** (~80% interaksi).
- Daftar kandidat mencakup seluruh katalog di luar `Seen_train` (kandidat EASE dan MostPopular dijamin identik).
- Pengguna tanpa film positif di data uji dikeluarkan dari keempat metrik pada fold tersebut.

| Fold | Rating Latih | Rating Uji | Positif Uji | Pengguna Dinilai | Pengguna Dikecualikan |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 79.747 | 19.937 | 11.029 | 942 | 1 |
| 2 | 79.747 | 19.937 | 11.043 | 942 | 1 |
| 3 | 79.747 | 19.937 | 11.043 | 940 | 3 |
| 4 | 79.747 | 19.937 | 11.051 | 939 | 4 |
| 5 | 79.748 | 19.936 | 11.032 | 941 | 2 |

### Perbedaan Model Evaluasi dan Model Demo

1. **Model Evaluasi (`ml/evaluate.py`)**: Dilatih ulang sebanyak 5 kali secara terpisah menggunakan ~80% data latih per fold (`79.747–79.748` rating) agar metrik `Precision@10`, `Recall@10`, `nDCG@10`, dan `Hit Rate@10` bebas dari kebocoran data (*data leakage*).
2. **Model Demo (`ml/train.py`)**: Dilatih satu kali menggunakan **100% data bersih** (`99.684` rating) setelah evaluasi selesai, lalu diekspor ke `ml/artifacts/model_arrays.npz` dan `ml/artifacts/manifest.json` (dengan validasi SHA-256, dimensi, urutan ID, `diag(B)=0`, dan `allow_pickle=False`). Backend FastAPI memuat artefak demo ini sekali saat startup agar pengguna aktif memperoleh rekomendasi berbasis seluruh riwayatnya. Model demo tidak pernah dipakai untuk menghitung metrik fold.

---

## 5. Hasil Evaluasi Top-10 dan Analisis Panjang Riwayat

### Perbandingan Rata-Rata 5-Fold Top-10 (`λ = 100`, `seed = 42`)

| Model | Precision@10 | Recall@10 | nDCG@10 | Hit Rate@10 |
| --- | ---: | ---: | ---: | ---: |
| **EASE (`λ = 100`)** | **0,2572** (±0,0031) | **0,2840** (±0,0061) | **0,3644** (±0,0035) | **0,8627** (±0,0104) |
| **MostPopular** | 0,1344 (±0,0033) | 0,1253 (±0,0039) | 0,1759 (±0,0043) | 0,6288 (±0,0103) |
| **Selisih (EASE − MostPopular)** | +0,1228 | +0,1587 | +0,1885 | +0,2338 |

*Simpangan baku sampel (`ddof = 1`) dihitung dari lima nilai fold. EASE mengungguli MostPopular pada keempat metrik di seluruh 5 fold.*

### Hasil EASE per Fold

| Fold | Precision@10 | Recall@10 | nDCG@10 | Hit Rate@10 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0,2572 | 0,2899 | 0,3683 | 0,8684 |
| 2 | 0,2535 | 0,2751 | 0,3597 | 0,8514 |
| 3 | 0,2574 | 0,2817 | 0,3636 | 0,8521 |
| 4 | 0,2559 | 0,2841 | 0,3630 | 0,8669 |
| 5 | 0,2621 | 0,2892 | 0,3673 | 0,8746 |
| **Rata-rata** | **0,2572** | **0,2840** | **0,3644** | **0,8627** |
| **Simpangan baku (`ddof=1`)** | **0,0031** | **0,0061** | **0,0035** | **0,0104** |

![Perbandingan Rata-Rata 5-Fold Top-10: EASE vs MostPopular](../hasil/perbandingan_metrik.png)

### Analisis Kelompok Panjang Riwayat Positif Latih (4.704 Pasangan Pengguna–Fold)

| Kelompok Positif Latih | Pasangan | Precision@10 | Recall@10 | nDCG@10 | Hit Rate@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–19 | 1.586 | 11,14% | 38,22% | 30,40% | 71,75% |
| 20–49 | 1.531 | 21,09% | 27,47% | 29,28% | 88,44% |
| 50 atau lebih | 1.587 | 44,76% | 19,48% | 49,37% | 98,68% |

![Pengaruh Panjang Riwayat Positif terhadap Metrik EASE@10](../hasil/pengaruh_panjang_riwayat.png)

- **Perbedaan Hit Rate@10 vs Precision@10**: `Hit Rate@10` (`86,27%`) menunjukkan proporsi pengguna uji yang menerima **minimal satu** film relevan di 10 besar, sedangkan `Precision@10` (`25,72%`) menunjukkan rata-rata proporsi film relevan dari 10 rekomendasi (~`2,57` film relevan per daftar 10 film, dibanding ~`1,34` untuk MostPopular).
- **Mengapa Precision naik saat Recall turun**: Pada pengguna berriwayat panjang (`50+`), jumlah film positif uji lebih banyak sehingga daftar 10 rekomendasi lebih mudah mencocokkan banyak judul (`Precision` naik ke `44,76%`), tetapi batas panjang daftar `K = 10` secara matematis membatasi cakupan terhadap total film positif uji (`Recall` turun ke `19,48%`).
- **Keterbatasan**: Pembagian 5-fold acak mengukur rekonstruksi interaksi yang disembunyikan, belum mengukur prediksi kronologis (*temporal split*) maupun pengguna baru tanpa riwayat (*cold-start* murni).

---

## 6. Peran Opsional TMDB & Supabase serta Cara Menjalankan

### Peran Opsional TMDB dan Supabase

- **TMDB (`ml/tmdb.py`)**: Bersifat opsional murni untuk memperkaya tampilan poster, *backdrop*, sinopsis, dan tautan trailer berdasarkan pencocokan eksak `(judul, tahun)` tanpa *fuzzy matching*. Metadata TMDB **tidak pernah** menjadi fitur EASE dan tidak mengubah skor maupun peringkat. Saat tidak tersedia, UI menampilkan poster tipografi bawaan.
- **Supabase PostgreSQL (`supabase/migrations/0001_init_layar.sql`, `ml/supabase_sync.py`, `apps/api/supabase_store.py`)**: Menyediakan skema 9 tabel berindeks dengan *Row Level Security* (RLS) serta adapter baca eksplisit melalui `LAYAR_DATA_MODE=supabase`. Mode bawaan `LAYAR_DATA_MODE=local` bekerja penuh secara offline memakai artefak `.npz` + `manifest.json` dan `hasil/ringkasan.json` tanpa memerlukan kredensial cloud.

### Instalasi dan Reproduksi (Windows PowerShell)

Jalankan perintah berikut dari root repositori (`LAYAR_EASE`) menggunakan Python `3.12+` (`uv`) dan Node.js `24+` (`pnpm` / `corepack pnpm`):

```powershell
# 1. Pastikan mode lokal aktif & pasang dependensi
$env:LAYAR_DATA_MODE = "local"
uv sync --frozen
pnpm --dir apps/web install --frozen-lockfile

# 2. Unduh dataset MovieLens 100K bila belum ada di data/raw/ml-100k/
uv run --frozen python -c "from pathlib import Path; from ml.data import download_movielens_100k; print(download_movielens_100k(Path('data/raw/ml-100k')))"

# 3. Latih model demo penuh & jalankan evaluasi 5-fold
uv run --frozen python -m ml.train
uv run --frozen python -m ml.evaluate

# 4. Jalankan seluruh pengujian otomatis & build
uv run --frozen pytest -q
uv run --frozen ruff check ml apps/api tests
pnpm --dir apps/web run typecheck
pnpm --dir apps/web run lint
pnpm --dir apps/web run test
pnpm --dir apps/web run build
```

Untuk menjalankan aplikasi web dan API secara lokal (buka di dua terminal terpisah):

```powershell
# Terminal 1 — Backend API FastAPI (http://127.0.0.1:8000)
$env:LAYAR_DATA_MODE = "local"
uv run --frozen uvicorn apps.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend Web Next.js (http://localhost:3000)
pnpm --dir apps/web run dev
```

---

## Daftar Pustaka

1. GroupLens. (1998). *MovieLens 100K Dataset*. University of Minnesota. https://grouplens.org/datasets/movielens/100k/
2. Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM Transactions on Interactive Intelligent Systems*, 5(4), Article 19. https://doi.org/10.1145/2827872
3. Steck, H. (2019). Embarrassingly shallow autoencoders for sparse data. *The World Wide Web Conference (WWW '19)*, 3251–3257. https://doi.org/10.1145/3308558.3313710
