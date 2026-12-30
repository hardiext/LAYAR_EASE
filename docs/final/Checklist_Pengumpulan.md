# Checklist Kesiapan Pengumpulan — LAYAR EASE

Evaluasi objektif seluruh gerbang kesiapan pengumpulan (Gates A–J). Proyek **tidak** dinyatakan siap unggah ke LMS sebelum gerbang yang berstatus `PENDING USER ACTION` diselesaikan secara manual oleh perwakilan kelompok.

| Gate | Kriteria | Status | Bukti / Catatan Aktual |
| :---: | --- | :---: | --- |
| **A** | Persyaratan algoritma akademik (*model-based CF* non-MF, ≥3 metrik, CV, UI input ID & rekomendasi) | **PASS** | EASE (`ml/model.py`), 4 metrik Top-K (`Precision`, `Recall`, `nDCG`, `Hit Rate`), 5-fold CV + 5×3 Nested CV, 4 tab UI web. |
| **B** | Kebenaran dataset & preprocessing MovieLens 100K | **PASS** | `100.000` → `99.991` (hapus `unknown`) → `99.684` bersih, `943` pengguna, `1.663` film, `55.198` positif; SHA-256 input terverifikasi. |
| **C** | Reproduksibilitas numerik (Fase 01–03) | **PASS** | Audit independen `max_recalc_diff = 0,0`; regresi baseline `0,0` delta terhadap `hasil/ringkasan.json` & Fase 02. |
| **D** | Integritas Nested Cross-Validation & anti-kebocoran | **PASS** | Hash 5 fold luar `b88eb633...` tetap; 15 hash fold internal tercatat; uji mutasi rating `outer_test` terbukti 0 efek pada seleksi parameter. |
| **E** | Fungsionalitas aplikasi (API + Web desktop & mobile) | **PASS** | 28 tes Python PASS, 3 tes Vitest PASS, `next build` PASS, 12 tangkapan layar aktual (`1440×900` & `390×844`) dengan `0` overflow & `0` console error. |
| **F** | Konsistensi model (baseline historis vs model akhir) | **PASS** | Baseline historis (`ml/artifacts/`, `λ=100`) tetap utuh; seleksi model akhir terisolasi (`ml/artifacts/final/`, `λ=200` via CV internal 5-fold) terdokumentasi jujur di `final_model_selection.json` & UI. |
| **G** | Kualitas PDF & DOCX laporan akhir | **PASS** | `docs/final/Laporan_LAYAR_EASE.docx` & `.pdf` + `Tanya_Jawab_LAYAR.docx` & `.pdf` dibuat dan diinspeksi visual per halaman (status `DRAF` karena Gate H). |
| **H** | Kelengkapan identitas kelompok | **PENDING USER ACTION** | Baru terkonfirmasi `01. Cholid Afiddrus Wijayanto (103112430012)`. **Nomor Kelompok** dan **Nama + NIM anggota 02–dst** wajib diisi sebelum menghapus label `DRAF`. |
| **I** | Ketersediaan kode sumber remote & akses dosen | **PENDING USER ACTION** | Perubahan Fase 01–04 masih berada di branch lokal `cholid/layar-review` (belum di-push ke `https://github.com/hardiext/LAYAR_EASE`). Cholid wajib push/merge sesuai kebijakan tim dan memastikan akses baca untuk **`yesy.diah@ittelkom-pwt.ac.id`**. |
| **J** | Instalasi bersih & kesiapan demonstrasi lokal | **PASS** | Arsip ZIP bersih terverifikasi instalasi & tes dari direktori sementara terisolasi; `Panduan_Demo_LAYAR.md` diverifikasi. |

## Tindakan Manual Terakhir Sebelum Unggah ke LMS

1. Lengkapi **Nomor Kelompok** serta **Nama & NIM seluruh anggota** pada `docs/final/Laporan_LAYAR_EASE.docx` lalu ekspor ulang ke PDF (dan hapus tanda `DRAF`).
2. Push perubahan yang sudah ditinjau ke `https://github.com/hardiext/LAYAR_EASE` (atau unggah arsip ZIP bersih yang sudah diverifikasi).
3. Pastikan akun dosen **`yesy.diah@ittelkom-pwt.ac.id`** sudah diberi akses baca ke repositori GitHub.
4. Satu perwakilan kelompok mengunggah PDF final ke LMS.
