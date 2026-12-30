# Laporan Penyelesaian Fase 05B — Notebook Akademik & Transparansi Algoritma (`REPORT_05B.md`)

**Status**: Selesai (Tidak Memulai Fase 05C)  
**Kebijakan Identitas**: Seluruh kolom nama mahasiswa, NIM, dan nomor kelompok dibiarkan kosong (*DEFERRED BY USER*).

---

## 1. Cakupan & Verifikasi Baseline
- **Repositori**: `C:\VS Code\LAYAR_EASE` · Cabang `cholid/layar-review` · `HEAD = a2fb7fe5afba4e1132fc97008d50d0027f54a53a` (+ perubahan Fase 04/04B/05B lokal tanpa modifikasi kode produksi aplikasi web maupun ML).
- **Verifikasi Arsip Baseline**:
  - `LAYAR_EASE_Release_04B.zip` SHA-256: `699f8b28bebc52321bdf71efc63a57437ef14ea4c21154df9948a2b8bfc5f990` (**UTUH**, tidak diubah).
  - `LAYAR_05A_Audit_20261229_1508.zip` SHA-256: `3df89ff5bc2d2f1235a3ffa48f3b687f41bc3e7caa779ac826d991f22952cb60` (**COCOK 100%**).
- **Versi Lingkungan**: Windows 11 Pro, `uv 0.13.12`, Python `3.12.10`, NumPy `2.3.5`, Pandas/SciPy/Matplotlib, `nbformat 4` (ternormalisasi valid).

## 2. Hasil Pengujian Utama Fase 05B

| Pengujian | Bukti | Hasil Aktual | Status |
|---|---|---|---|
| Eksekusi `LAYAR_EASE_Academic_Notebook.ipynb` (`DEMO`) Run 1 & Run 2 (kernel bersih) | `evidence/notebook_exec_05b.json` | 16/16 sel kode lulus (`33,55` dtk & `17,38` dtk), `nbformat_valid = true`, output 100% deterministik identik | **PASS** |
| Eksekusi Offline Notebook (`LAYAR_DATA_DIR` lokal + *proxy sinkhole*) | `evidence/notebook_offline_05b.json` | `17,16` dtk, 0 akses jaringan, `nbformat_normalized_valid = true` | **PASS** |
| Eksekusi Google Colab Daring (*Hosted Colab*) | `evidence/notebook_exec_05b.json` | Belum dijalankan di sesi Google Colab daring berotorisasi | **UNVERIFIED** |
| Paritas Notebook vs Model Produksi (`PARITY_05B.csv`) | `PARITY_05B.csv`, `evidence/parity_05b_summary.json` | `40/40` baris (User 1 & 42 × Top-10 × `λ=100` & `λ=200`): `0` gagal, `0` selisih peringkat/ID, `max_abs_diff = 4,996e-16` (tol `1e-10`) | **PASS** |
| Reproduksi Segar Penuh 5-Fold Nested CV (`CV_05B.csv`) | `CV_05B.csv`, `evidence/nested_cv_05b_summary.json` | **205 fit segar** (90 EASE inner + 90 Item-KNN inner + 25 outer) dalam `259,15` dtk; `λ=500` & `N=100` di **5/5** fold luar; `max_abs_diff vs Phase 03 = 1,11e-16`; `306/306` baris PASS | **PASS** |
| Koreksi Temuan `F01` (rute `/explain/{movie_id}` + sampul kosong) | `evidence/Laporan_LAYAR_EASE_05B.{docx,pdf}`, `evidence/f01_verification_05b.json` | 26 halaman, 11 URI aktif, `/api/v1/users/{user_id}/explain/{movie_id}` terverifikasi di hal. 10, `0` `/explanations`, sel identitas sampul 100% kosong (diverifikasi visual) | **PASS** |
| Koreksi Temuan `F02` (sinkronisasi arsip & log progres) | `LAYAR_EASE_05B_Companion.zip` & `LAYAR_EASE_Release_05B.zip` | `docs/progres-layar.md` dibekukan sebelum pengemasan; digest arsip rilis 05B cocok 100% dengan staging beku; SHA-256 disimpan eksternal | **PASS** |

## 3. Keputusan Terpisah Fase 05B

| Dimensi | Keputusan | Catatan |
|---|---|---|
| Eksekusi `DEMO` Lokal | **PASS** | Reproduksibel 2× dari kernel bersih + teruji offline (`17,16` dtk). |
| Eksekusi *Hosted Google Colab* | **UNVERIFIED** | Menunggu uji jalankan langsung di sesi Google Colab daring oleh pengguna. |
| Keterlacakan Kode (*Code Traceability*) | **PASS** | 16 jangkar notebook + 16 pertanyaan pada `BARIS_KODE_05B.md` terverifikasi ke baris fisik & AST produksi. |
| Paritas Produksi (`λ=100` & `λ=200`) | **PASS** | `40/40` baris Top-10 cocok eksak (`max_abs_diff = 4,996e-16`). |
| Nested CV Lengkap (5/5 Fold Segar) | **PASS** | Seluruh 5 fold luar & 180 inner fit direproduksi segar (`max_diff = 1,11e-16`). |
| Penutupan Temuan `F01` & `F02` | **PASS** | `F01` tertutup pada salinan `Laporan_LAYAR_EASE_05B.{docx,pdf}`; `F02` tertutup pada arsip rilis baru `LAYAR_EASE_Release_05B.zip` (arsip 04B tetap utuh). |
| Kesiapan Pengumpulan LMS | **PENDING USER ACTION / DEFERRED** | Menunggu pengisian identitas kelompok, uji Colab daring, push remote, dan akses `yesy.diah@ittelkom-pwt.ac.id`. |

## 4. Rekomendasi Fase Berikutnya: **GO untuk Fase 05C**
Seluruh prasyarat teknis Fase 05B (`DEMO`, bukti matematis 4×3, keterlacakan baris kode, paritas produksi, reproduksi penuh 5-fold Nested CV, serta perbaikan `F01` dan `F02`) berstatus **PASS** dengan 0 pelanggaran privasi dan 0 perubahan pada kode produksi aplikasi web maupun ML.
