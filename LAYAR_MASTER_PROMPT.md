# LAYAR — Master Prompt Antigravity

## Cara pakai untuk pemilik proyek

Letakkan file ini di root proyek, sejajar dengan folder data. File ini sudah lengkap tanpa V1 atau V2 terpisah. Simpan laporan PDF dan kode asli jika tersedia. Data MovieLens berada di data/raw/ml-100k/. Biarkan data/processed/ dibuat oleh program.

Kirim satu perintah berikut ke Antigravity sesuai kebutuhan. Contoh-contoh ini adalah pilihan untuk pengguna, jangan jalankan sekaligus.

- Mulai: `Baca LAYAR_MASTER_PROMPT.md sampai selesai dan jalankan MODE INTI sekarang.`
- Lanjut jika terputus: `Baca LAYAR_MASTER_PROMPT.md dan TASKS.md. LANJUTKAN mode terakhir dari tahap paling awal yang belum lulus.`
- Setelah demo disetujui: `Baca LAYAR_MASTER_PROMPT.md dan jalankan MODE LANJUTAN.`
- Audit: `Baca LAYAR_MASTER_PROMPT.md dan jalankan MODE AUDIT pada implementasi saat ini.`

## Instruksi untuk Antigravity

Bertindak sebagai principal software engineer, ML engineer, reviewer akademik, dan desainer antarmuka. Kerjakan kode nyata. Pertahankan fungsi yang sudah teruji. Jangan menyamakan build berhasil dengan aplikasi berjalan benar. Utamakan kebenaran hasil, kemampuan mengulang eksperimen, dan kemudahan demo.

Jika GEMINI.md belum tersedia, buat ringkasan singkat tentang konvensi proyek, metode, arsitektur, pengujian, dan cara melanjutkan pekerjaan. Jangan menimpa instruksi yang sudah ada. Catat mode aktif di TASKS.md. Gunakan perubahan terarah, hindari membaca ulang file yang tidak berubah, dan jangan cetak ulang kode panjang ke chat.

**LANJUTKAN** — Periksa status repo dan bukti di TASKS.md. Ulang pemeriksaan terkait perubahan terbaru. Pertahankan hasil yang masih sah. Lanjutkan dari tahap yang belum terbukti selesai dalam mode aktif. Jangan beralih mode otomatis.

**MODE AUDIT** — Audit hanya cakupan yang sudah diimplementasikan. Tinjau perhitungan EASE, deduplikasi, kebocoran antar-fold, evaluasi, kesesuaian API dengan UI, konfigurasi database bila tersedia, responsivitas dan aksesibilitas. Jalankan tes nyata. Untuk setiap temuan tulis tingkat keparahan Critical, High, Medium, atau Low, lokasi file, langkah reproduksi, hasil aktual dan hasil yang diharapkan. Perbaiki masalah yang terkonfirmasi secara lokal dengan perubahan terarah. Tambahkan tes regresi, ulangi pemeriksaan, dan laporkan bukti sebelum serta sesudah. Jangan mengubah acuan PDF. Bedakan kesalahan terkonfirmasi dari dugaan dan keterbatasan lingkungan. Akhiri dengan daftar risiko tersisa.

---

## Kontrak implementasi dan verifikasi

Baca seluruh file sekali. Ikuti urutan kerja A–F berikut. Bagian 1–9 di bawahnya adalah spesifikasi teknis untuk setiap tahap. Dokumen ini menggantikan V1 dan V2. Untuk MODE AUDIT, gunakan bagian teknis sebagai kriteria pemeriksaan tanpa memulai fitur baru. Selesaikan tugas dengan mengubah dan menguji file di workspace. Gunakan bahasa Indonesia untuk laporan progres. Jika belum menerima perintah khusus, jalankan MODE INTI.

## Mode kerja

- MODE INTI — jalankan A–D. Hasil pertama yang harus bisa dicoba adalah demo lokal satu halaman, memakai MovieLens asli, beserta evaluasi yang dapat diulang. Setelah D, tunjukkan hasil desktop dan mobile untuk ditinjau pemilik proyek. Tunda halaman sekunder, cloud, TMDB dan deployment. Jangan membuat halaman kosong untuk menunjukkan progres.
- MODE LANJUTAN — jalankan E–F setelah diperintahkan. Pertahankan alur inti yang sudah lulus. Jika diminta melanjutkan pekerjaan terputus, baca TASKS.md, periksa perubahan sejak tes terakhir dan lanjutkan tahap paling awal yang belum terverifikasi.
- MODE PERBAIKAN — reproduksi masalah yang dilaporkan, tambahkan tes regresi bila memungkinkan, lakukan perubahan sekecil mungkin dan ulang tes terkait. Jangan mendesain ulang komponen atau melatih ulang model saat tugasnya hanya memperbaiki tampilan.

## Aturan bukti

1. Tiap tahap memiliki status TODO, RUNNING, PASS, FAIL, atau BLOCKED. PASS hanya bila pemeriksaan wajib benar-benar dijalankan dan hasilnya sesuai. Hasil yang tidak dapat diverifikasi harus ditandai BLOCKED beserta penyebab. Catat status reproduksi PDF secara terpisah dari status berfungsi secara lokal.
2. Buat satu TASKS.md singkat. Untuk tiap tahap catat perintah nyata dari root proyek, exit code, angka aktual, path artefak atau screenshot, dan kendala. Jangan mengarang log. Simpan log panjang yang sudah dibersihkan dari rahasia di direktori lokal yang diabaikan git. Hindari laporan progres berulang.
3. Jika tes gagal, periksa akar sebab, lakukan perbaikan, ulangi tes yang gagal dan tes regresi. Jangan menghapus assertion, melemahkan tes, mengubah ekspektasi acuan, atau menelan exception demi status hijau. Bila kendala eksternal menghalangi satu tahap, lanjutkan pekerjaan independen. Jangan menandai tahap bergantung sebagai PASS.
4. Jangan memakai git reset --hard, git clean, penghapusan massal, atau menimpa .env dan file pengguna. Jangan membaca nilai rahasia ke chat. Jangan memasang tool global, mengubah remote, atau mengirim data ke layanan eksternal tanpa izin. Gunakan dependensi lokal yang dibutuhkan saja. Jangan mengubah instruksi repo untuk menghindari pemeriksaan.
5. Jangan tampilkan data contoh pada aplikasi. Fixture sintetis hanya untuk tes. Jika model, data, atau evaluasi belum ada, tampilkan kondisi sebenarnya dan langkah pemulihan. Tombol yang terlihat harus bekerja.

## Urutan eksekusi dan syarat lulus

### A — Audit repo dan rencana perubahan
Periksa bagian 1 dan 3. Ringkas maksimal 8 baris tentang apa yang sudah ada, apa yang kurang, file yang akan disentuh, dan tes awal. Identifikasi kode yang dapat dipakai ulang. Jika repo kosong, scaffold hanya yang diperlukan untuk tahap berjalan. Jika kode lama berjalan, simpan contoh output sebelum mengubahnya. Lanjutkan tanpa menunggu persetujuan untuk perubahan lokal rutin.

### B — Data dan mesin rekomendasi
Ikuti bagian 4–5. Mulai dengan tes kecil yang hasilnya bisa dihitung manual. Tes wajib tambahan berikut harus lulus.

- Dua rating untuk judul dan tahun yang sama harus menyisakan yang terbaru. Uji timestamp sama dan ID berlainan. Film judul sama dengan tahun berbeda harus tetap terpisah.
- Pengguna yang memberi rating 1 pada A dan 5 pada B hanya memiliki B sebagai sinyal positif, tetapi kedua film harus tersaring. Pastikan item_id asli yang tidak berurutan tidak tertukar dengan indeks array.
- Uji skor seri, urutan ID, diag(B)=0, serta jumlah kontribusi positif DAN negatif. Uji pengguna tanpa positif dan ID tidak dikenal secara terpisah.
- Buat manifest berisi hash file masukan, urutan ID, konfigurasi, versi dependensi dan dimensi artefak. Tolak artefak yang tidak cocok satu sama lain. Jangan memuat pickle dari sumber tak tepercaya.
- Lulus B jika tes berhasil, pipeline data asli berjalan, dan perbedaan hitungan dengan PDF sudah ditelusuri. Jika data berbeda, nyatakan reproduksi belum cocok. Jangan pernah mengubah data untuk mencapai angka acuan.

### C — Evaluasi yang dapat diaudit
Ikuti bagian 6. Sebelum menjalankan lima fold, uji evaluator secara independen.

- Contoh manual pada K=10. Ada 3 film positif uji. Dua ditemukan di posisi 1 dan 3. Precision=0,2, Recall=2/3, Hit Rate=1, nDCG=1,5/(1+1/log2(3)+0,5). Uji juga nol hit, tidak ada positif uji, dan jumlah positif di atas 10.
- Assertion per fold wajib membuktikan train dan test tidak beririsan, gabungan lima test set tepat mencakup semua rating bersih satu kali, dan masker kandidat EASE sama dengan MostPopular. Uji bahwa rating yang disembunyikan masih bisa menjadi kandidat.
- Acuan laporan halaman 5 untuk diagnosis saja. Jumlah rating uji [19937,19937,19937,19937,19936], positif uji [11029,11043,11043,11051,11032], pengguna dievaluasi [942,942,940,939,941]. Bandingkan angka aktual dan delta, termasuk rata-rata metrik halaman 6 hingga empat desimal. Jangan memakai referensi sebagai input algoritma.
- Lulus C bila kedua model telah diuji penuh dan file hasil bisa dibaca kembali. Laporkan MATCH atau DIFF terhadap PDF secara terpisah. Jika DIFF, cek pemetaan ID, urutan sebelum shuffle, implementasi RNG, offset pembagian, tie-break, masker dan agregasi. Catat bagian yang belum diketahui. Jangan menyimpulkan model menang jika hasil tidak mendukungnya.

### D — Satu alur utuh yang layak ditunjukkan
Gunakan bagian 2, 7, 8 dan 9. Bangun API lokal, halaman Temukan, rincian alasan, serta tampilan evaluasi. Gunakan kontrak JSON yang konsisten. Cek langsung bahwa hasil CLI → API → browser sesuai untuk pengguna yang sama. Jangan jadikan keberhasilan build sebagai pengganti tes interaksi.

- Uji urutan ID 1 → 42 → 685 → ID tidak valid → 1. Verifikasi pergantian sumber peringkat, jumlah hasil 5/10/20, dan tidak ada hasil lama. Perlambat respons ID pertama di tes untuk memastikan respons terakhir yang dipilih pengguna menang.
- Uji bahwa 5 hasil pertama konsisten antara pilihan 5, 10, dan 20. Hero dihitung satu kali. Jika pengguna punya kurang dari K kandidat, tampilkan yang tersedia dan jelaskan.
- Tinjau 1440×900 dan 390×844. Pada tampilan awal input dan tombol harus terlihat tanpa scroll. Pada hasil, judul film harus dominan, ID aktif tetap terlihat, dan alasan dapat dibuka serta ditutup dengan keyboard. Cek judul panjang, tanpa gambar, API mati, fokus setelah menutup dialog, dan tidak ada overflow horizontal.
- Jika tersedia, gunakan browser atau Playwright untuk membuka web yang benar-benar berjalan. Ambil screenshot aktual, buka dan periksa gambarnya, perbaiki cacat, lalu ambil ulang. Jika browser tidak tersedia, berikan langkah cek manual dan status visual BLOCKED.
- Beri ringkasan demo, perintah menjalankan ulang, dan bukti. Akhiri MODE INTI di sini agar arah visual bisa ditinjau sebelum digandakan ke halaman lain.

### E — Integrasi setelah demo disetujui
Implementasikan Supabase, metadata TMDB opsional, Riwayat, dan Profil Selera. Uji kesetaraan hasil mode lokal dan Supabase untuk ID yang sama jika akses tersedia. Cache metadata tanpa memengaruhi skor. Jangan melakukan migrasi remote tanpa izin. Jalankan kembali pemeriksaan D.

### F — Penyerahan
Lengkapi bagian 9. Dari direktori bersih sementara yang terpisah dari pekerjaan pengguna, uji ulang setup bila memungkinkan. Bedakan perintah yang benar-benar diuji di Windows dari perintah yang baru disiapkan. Sajikan tabel singkat berisi tahap, status, bukti, dan kendala, lalu satu langkah berikutnya yang paling penting.

---

# Spesifikasi teknis

Bertindak sebagai engineer full-stack, praktisi sistem rekomendasi, dan desainer produk. Kerjakan langsung di workspace ini sesuai mode yang diminta. Gunakan Bahasa Indonesia untuk UI, dokumentasi, dan komunikasi. Gunakan bahasa Inggris untuk identifier kode. Targetnya tugas kelompok CLO 2 dan presentasi yang dapat dipertanggungjawabkan.

## 1. Mulai dari kondisi proyek

- Baca GEMINI.md dan instruksi repo jika ada. Periksa git status, struktur, lockfile, data/raw/ml-100k, dan laporan Laporan_Layar_EASE*.pdf apabila tersedia. Jangan menimpa pekerjaan pengguna. Jika ada Layar_Source.zip, periksa dan ekstrak secara aman ke direktori terpisah sebelum mengintegrasikannya.
- Cari recsys.py, evaluasi.py, app.py, hasil/, dan tes lama. Jika ada, jalankan tes awal, pelajari pemetaan ID, rumus, split, serta perilaku UI. Gunakan kembali implementasi yang benar. Pisahkan refactor UI dari perubahan metode. Dokumentasikan ketidaksesuaian dengan laporan.
- Jika kode asli tidak tersedia, implementasikan ulang berdasarkan spesifikasi ini dan nyatakan sebagai reimplementasi. Jangan mengklaim hasil identik sebelum diuji.
- Buat atau perbarui TASKS.md berisi urutan kerja, status, bukti tes, dan hambatan. Setelah rencana singkat, langsung kerjakan tanpa menunggu persetujuan untuk perubahan lokal rutin. Baca ulang hanya bagian yang relevan saat melanjutkan.

## 2. Hasil yang wajib bisa didemokan

Seseorang mengetik ID pengguna MovieLens yang valid, memilih 5, 10, atau 20 film (default 10), lalu menekan “Tampilkan film” atau Enter. Tampilkan ID aktif, jumlah riwayat yang disaring, dan hasil berurutan berisi peringkat, judul, tahun, genre, serta skor. Klik judul untuk membuka rincian dan penjelasan rekomendasi. Ganti ID tanpa menyisakan hasil pengguna sebelumnya. Tidak perlu login.

Prioritaskan satu alur ini dari data asli sampai browser sebelum mengembangkan fitur tambahan. Aplikasi tetap bisa didemokan secara lokal tanpa kredensial cloud atau akses internet setelah dependensi dan dataset tersedia.

## 3. Arsitektur

- apps/web — Next.js App Router, TypeScript strict, Tailwind CSS, Motion for React, Lucide React, Recharts. Gunakan pnpm.
- apps/api — Python, FastAPI, Pydantic, Uvicorn. Gunakan uv. Pertahankan kompatibilitas dengan Python 3.12 dan NumPy 2.3.5 bila sesuai kode asli.
- ml/ — modul Python bersama untuk preprocessing, EASE NumPy, MostPopular, penjelasan, evaluasi, dan ekspor artefak. Pandas boleh untuk ETL. Satu implementasi scoring dipakai CLI dan API. Jangan menambahkan PyTorch, DAE, matrix factorization, atau LLM.
- data/raw/ml-100k/ untuk sumber, data/processed/ untuk hasil pembersihan, ml/artifacts/ untuk bobot dan mapping, hasil/ untuk eksperimen. Sesuaikan struktur bila ada repo yang sudah berjalan.
- Supabase PostgreSQL untuk penyimpanan terintegrasi. Buat adapter terpisah untuk membaca artefak lokal agar demo offline tetap memakai hasil nyata. Pilih mode local atau supabase secara eksplisit lewat konfigurasi. Jika mode Supabase gagal, tampilkan kesalahan yang jujur.
- Siapkan konfigurasi deployment web ke Vercel dan API ke Render setelah demo lokal lulus. Jangan deploy, push, mengubah database remote, memberikan akses, atau mengunggah tugas tanpa izin eksplisit.

## 4. Data MovieLens 100K

1. Temukan u.data, u.item dan u.genre di data/raw/ml-100k/. Jangan ubah file asli. Jika belum tersedia, sediakan perintah unduh dari https://files.grouplens.org/datasets/movielens/ml-100k.zip dengan ekstraksi aman dan verifikasi checksum dari sumber tepercaya bila tersedia. Jangan mengarang checksum. Jangan commit data mentah, turunannya, bobot, atau secrets.
2. Baca u.data sebagai TSV tanpa header (user_id, item_id, rating, timestamp), u.item dengan pemisah | dan encoding Latin-1. Cocokkan kolom genre dengan u.genre. Pertahankan judul asli untuk tampilan.
3. Hapus film berjudul unknown. Gabungkan judul dan tahun yang identik secara deterministik, simpan pemetaan ID asli ke ID acuan. Hindari fuzzy matching. Untuk rating ganda pengguna pada film yang sama, simpan timestamp terbaru. Jika seri, pilih item_id asli terkecil. Ikuti kode lama untuk aturan ID acuan, atau gunakan ID minimum dan dokumentasikan asumsi jika kode tidak ada.
4. Buat dua matriks terpisah. X bernilai 1 untuk rating 4–5, dan 0 untuk lainnya. Seen menandai seluruh rating 1–5. Rating rendah tetap menghalangi film muncul kembali. Simpan mapping dua arah, statistik per tahap, dan hash input.
5. Cocokkan angka berikut sebagai pemeriksaan laporan, jangan digunakan sebagai pengganti penghitungan. Awal 100.000 rating, 943 pengguna, 1.682 ID film. Setelah unknown tersisa 99.991 rating. Setelah deduplikasi tersisa 99.684 rating, 1.663 film dan 55.198 rating positif. Jika berbeda, laporkan selisih dan cari penyebabnya mulai dari tahap pertama yang berbeda.

## 5. Model EASE dan alasan rekomendasi

Gunakan float64, X berbentuk pengguna × film, lambda tetap 100 pada seluruh fold. Gunakan NumPy dengan operasi matriks yang setara dengan rumus ini.

    G = X.T @ X
    P = np.linalg.solve(G + 100.0 * np.eye(G.shape[0]), np.eye(G.shape[0]))
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    scores = X[u] @ B

Pastikan X bertipe numerik yang aman sebelum perkalian. Mask seluruh film dalam Seen[u] sebelum ranking. Urutkan skor menurun, tie-break ID acuan menaik. Jangan membulatkan sebelum mengurutkan. Skor EASE bukan persentase.

Untuk film j, hitung kontribusi tiap film i dalam riwayat positif melalui X[u,i] * B[i,j]. Tampilkan sampai tiga kontribusi positif terbesar di panel “Kenapa film ini?”. Jika tidak ada kontribusi positif, jelaskan dengan jujur. Uji bahwa jumlah semua kontribusi bertanda sebelum penyaringan sama dengan skor mentah hingga toleransi numerik.

Jika ID valid tidak punya rating positif, gunakan MostPopular berdasarkan jumlah pengguna unik dengan rating 4–5. Tetap saring semua film yang sudah dinilai. Labeli “Berdasarkan popularitas” dan tampilkan jumlah pengguna yang menyukai, tanpa mengklaim personalisasi. ID tidak dikenal harus mendapat pesan validasi tersendiri.

## 6. Eksperimen akademik

- Buat 5-fold khusus dengan seed 42. Jangan gunakan u1.base atau u1.test bawaan. Pada tiap pengguna, acak kelompok rating 4–5 dan 1–3 secara terpisah, lalu bagikan bergiliran ke lima fold. Setiap pasangan hasil deduplikasi menjadi uji tepat sekali.
- Pertahankan algoritma RNG, urutan data, dan posisi awal pembagian dari kode asli bila ada. Jika tidak ada, gunakan urutan stabil dan offset round-robin berlanjut untuk menyeimbangkan fold. Simpan detail dan assignment agar dapat direproduksi. Seed saja tidak menjamin split identik.
- Bangun ulang X, Seen, B, dan popularitas hanya dari data latih setiap putaran. Jangan pernah memfilter film uji berdasarkan Seen dari seluruh dataset. Gunakan seluruh katalog di luar riwayat latih, dengan pengguna dan kandidat identik untuk kedua metode. Evaluasi pengguna dengan minimal satu positif uji. Laporkan jumlah yang dikeluarkan.
- Hitung Precision@10 = hits/10, Recall@10 = hits/jumlah positif uji, Hit Rate@10 = 1 bila ada hit, serta nDCG@10 dengan relevansi biner dan diskonto 1/log2(posisi+1) mulai posisi 1. IDCG memakai min(10, jumlah positif uji).
- Rata-ratakan per pengguna di tiap fold, kemudian ambil rata-rata lima fold berbobot sama dan simpangan baku sampel (ddof=1). Analisis kelompok riwayat positif latih 0–19, 20–49, dan 50+ dengan setiap pasangan pengguna-fold berbobot sama.
- Ekspor hasil/per_fold.csv, hasil/per_pengguna.csv, hasil/ringkasan.json, konfigurasi eksperimen, dan grafik. Bandingkan angka aktual dengan angka referensi berikut dalam urutan Precision, Recall, nDCG, Hit Rate.
  - EASE 0,2572 / 0,2840 / 0,3644 / 0,8627.
  - MostPopular 0,1344 / 0,1253 / 0,1759 / 0,6288.
- Dilarang memasukkan angka referensi ke UI sebagai hasil aktual, memanipulasi split, atau mencari seed demi mencocokkan angka. Tulis docs/reproduksi.md dengan rincian perbedaan. Jika belum diuji, tampilkan “Evaluasi belum dijalankan”.
- Setelah evaluasi, latih model demo dengan semua data bersih. Simpan B, X, Seen, mapping, versi dan hash yang konsisten. Muat sekali saat API mulai. Jangan melatih per request atau memakai model demo untuk menghitung metrik fold.

## 7. Backend dan integrasi

Sediakan endpoint berikut dengan kontrak respons bertipe, validasi, penanganan error, dan tes.

    GET /health
    GET /api/v1/users/{id}
    GET /api/v1/users/{id}/ratings
    GET /api/v1/users/{id}/recommendations?limit=10
    GET /api/v1/users/{id}/explain/{movie_id}
    GET /api/v1/movies/{movie_id}
    GET /api/v1/evaluation
    GET /api/v1/evaluation/folds

Buat migrasi SQL dan importer batch idempotent untuk users, movies, ratings, genres, movie_genres, movie_metadata, model_versions, evaluation_results, dan fold_results. Pakai primary key, foreign key, unique constraint, indeks, serta RLS. Hindari menyalin demografi yang tidak diperlukan. Batasi CORS pada origin yang dikonfigurasi. Hanya backend memegang kredensial privat. Sediakan .env.example dengan placeholder dan .gitignore.

TMDB opsional untuk poster, backdrop, sinopsis, dan trailer. Cocokkan judul serta tahun, simpan ID terverifikasi, tangani kecocokan ambigu tanpa menebak, dan ikuti persyaratan atribusi. Jangan jadikan metadata ini fitur EASE. Bila aset tidak tersedia, gunakan komposisi tipografi film yang tetap rapi. Jangan memakai poster film lain untuk mengisi ruang kosong.

## 8. Arah desain LAYAR

Buat identitas sinematik khas program festival film. Pertahankan karakter laporan melalui hijau tua, krem hangat, dan aksen koral secukupnya. Gunakan latar #090E0D, permukaan #111A18, teks #F5F1E8, aksen #F28B63. Coba Instrument Serif untuk judul dan Geist Sans untuk kontrol dengan fallback lokal. Gunakan komposisi editorial, ruang kosong, dan hierarki yang kuat.

- Beranda “Temukan” langsung menampilkan input User ID, pilihan jumlah film, dan tombol aksi di layar pertama. Berikan pilihan ID contoh dari data aktual. Sesudah submit, unggulkan rekomendasi pertama sebagai hero dengan judul film, tahun, genre, dan “Kenapa film ini?”. Tampilkan sisa peringkat dalam grid poster tanpa menduplikasi peringkat pertama.
- “Riwayat” menampilkan film yang telah dinilai, filter genre, rating, dan urutan. “Profil Selera” merangkum preferensi berdasarkan data yang dapat ditelusuri. Jangan mengarang kepribadian pengguna.
- “Evaluasi” memakai tata letak editorial terang seperti laporan. Sajikan perbandingan EASE dan MostPopular, tabel lima fold, simpangan baku, dan penjelasan arti metrik dengan bahasa sederhana. Pilihan 5/10/20 di beranda tidak mengubah evaluasi @10.
- Hindari template dashboard SaaS, gradient ungu, neon, glassmorphism, badge berlebihan, kartu bertumpuk, angka palsu, dan teks promosi generik. Gunakan animasi halus yang mendukung interaksi.
- Sediakan loading, empty state, error, navigasi keyboard, fokus yang terlihat, reduced motion, dan layout responsif. Batalkan atau abaikan respons lama ketika ID berubah.

## 9. Uji penerimaan dan penyerahan

- Tes preprocessing, ID mapping, anti-leakage, diagonal nol, penyaringan rating rendah, tie-break, kontribusi, dan metrik dengan contoh kecil yang dapat dihitung manual. Data sintetis hanya boleh digunakan dalam tes.
- Uji ID 1, 42, dan 685. Laporan menyebut film pertama Schindler's List untuk ID 1, The Rock untuk ID 42 dengan kontribusi terbesar A Time to Kill, dan fallback popularitas untuk ID 685. Periksa dari data. Jangan hardcode perilaku per ID.
- Uji limit 5/10/20, ID invalid, pergantian ID cepat, serta kegagalan jaringan. Jalankan pytest, tes lama bila ada, lint, typecheck, build produksi, dan smoke test API. Bila browser tersedia, periksa desktop 1440px dan mobile 390px serta simpan screenshot input, dua hasil berbeda, panel kontribusi, fallback, dan evaluasi di docs/screenshots/.
- Sertakan README.md dengan langkah Windows PowerShell yang sudah diuji untuk instalasi, persiapan data, evaluasi, model demo, API, web, dan tes. Sediakan satu perintah praktis untuk memulai demo setelah setup.
- Dokumentasikan cara tim mengulang eksperimen, keterbatasan split acak, dan cara membedakan Hit Rate dari Precision. Jangan mengubah laporan PDF asli atau mengarang identitas kelompok.
- Jika akses cloud, dataset, atau tool tertentu belum tersedia, lanjutkan bagian independen. Jangan menyebut integrasi lulus tanpa bukti. Akhiri dengan daftar pekerjaan selesai, tes dan hasil aktual, selisih terhadap laporan, URL lokal yang aktif jika ada, serta langkah tersisa.

Jalankan mode yang diminta sesuai urutan di awal dokumen.
