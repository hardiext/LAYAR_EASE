"""Deterministic Phase 04B generator for docs/release-04b/ DOCX and HTML-to-PDF sources.

Produces:
- docs/release-04b/Laporan_LAYAR_EASE_04B.docx
- docs/release-04b/Tanya_Jawab_LAYAR_04B.docx
- scratch/Laporan_LAYAR_EASE_04B.html (rendered to PDF via Chrome)
- scratch/Tanya_Jawab_LAYAR_04B.html (rendered to PDF via Chrome)
"""

from __future__ import annotations

import base64
import csv
import html
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(r"C:\VS Code\LAYAR_EASE")
FINAL_DIR = ROOT / "docs" / "final"
RELEASE_DIR = ROOT / "docs" / "release-04b"
SCRATCH_DIR = Path(
    r"C:\Users\ThinkPad\.gemini\antigravity\brain\39b6a2cf-7193-4699-bffe-c20c1694239b\scratch"
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fmt(val: float | str, digits: int = 4) -> str:
    return f"{float(val):.{digits}f}".replace(".", ",")


def _fmt_int(val: int | float | str) -> str:
    return f"{int(round(float(val))):,}".replace(",", ".")


def _img_b64(path: Path) -> str:
    return f"data:image/png;base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _configure_docx(doc: Document) -> None:
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(2.5)
        footer = section.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = fp.add_run("Halaman ")
        run.font.name = "Times New Roman"
        run.font.size = Pt(10)
        fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
        fp._p.append(fld)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def _add_hyperlink(paragraph, url: str, text: str) -> None:
    part = paragraph.part
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1D4ED8")
    rPr.append(color)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rPr.append(rFonts)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "22")
    rPr.append(sz)
    new_run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    for run in p.runs:
        run.font.name = "Times New Roman"
        run.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
        if level == 1:
            run.font.size = Pt(14)
        elif level == 2:
            run.font.size = Pt(12.5)
        else:
            run.font.size = Pt(12)


def _add_table(doc: Document, headers: list[str], rows: list[list[str]], caption: str | None = None) -> None:
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(3)
        cp.paragraph_format.keep_with_next = True
        r = cp.add_run(caption)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.5)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for idx, text in enumerate(headers):
        hdr_cells[idx].text = text
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="18181B"/>')
        hdr_cells[idx]._tc.get_or_add_tcPr().append(shading)
        for p in hdr_cells[idx].paragraphs:
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(2)
            for run in p.runs:
                run.bold = True
                run.font.name = "Times New Roman"
                run.font.size = Pt(9.5)
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row_vals in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        for c_idx, val in enumerate(row_vals):
            cells[c_idx].text = str(val)
            for p in cells[c_idx].paragraphs:
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.space_after = Pt(2)
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(9.5)
            if r_idx % 2 == 1:
                shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F4F4F5"/>')
                cells[c_idx]._tc.get_or_add_tcPr().append(shading)


def _add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 5.6) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_in))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(8)
    r = cp.add_run(caption)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)


def _add_equation(doc: Document, eq_text: str, eq_num: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(5)
    r1 = p.add_run(f"{eq_text}     ({eq_num})")
    r1.font.name = "Cambria Math"
    r1.font.size = Pt(11.5)


def _add_code_block(doc: Document, title: str, code: str) -> None:
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    tp.paragraph_format.space_before = Pt(6)
    tp.paragraph_format.space_after = Pt(2)
    tp.paragraph_format.keep_with_next = True
    tr = tp.add_run(title)
    tr.bold = True
    tr.font.name = "Times New Roman"
    tr.font.size = Pt(10)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.1
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Cm(0.4)
    r = p.add_run(code)
    r.font.name = "Consolas"
    r.font.size = Pt(8.5)


def _html_table(headers: list[str], rows: list[list[str]], caption: str | None = None) -> str:
    cap_html = f'<div class="tbl-caption">{html.escape(caption)}</div>' if caption else ""
    ths = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = []
    for row in rows:
        tds = "".join(f"<td>{html.escape(str(c))}</td>" for c in row)
        trs.append(f"<tr>{tds}</tr>")
    return f'{cap_html}<table><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table>'


def _html_fig(img_path: Path, caption: str, max_w: str = "92%", max_h: str = "340px") -> str:
    return (
        f'<figure><img src="{_img_b64(img_path)}" style="max-width:{max_w};max-height:{max_h};width:auto;height:auto;" />'
        f"<figcaption>{html.escape(caption)}</figcaption></figure>"
    )


def _html_eq(eq_html: str, eq_num: str) -> str:
    return f'<div class="eq"><span class="eq-body">{eq_html}</span><span class="eq-num">({eq_num})</span></div>'


def _html_code(title: str, code: str) -> str:
    return f'<div class="code-title">{html.escape(title)}</div><pre class="code-box">{html.escape(code)}</pre>'


def _matrix_rows_int(mat: list[list[int]], row_prefix: str) -> list[list[str]]:
    return [[f"{row_prefix}{i + 1}"] + [str(v) for v in row] for i, row in enumerate(mat)]


def _matrix_rows_float(mat: list[list[float]], row_prefix: str, digits: int = 4) -> list[list[str]]:
    return [[f"{row_prefix}{i + 1}"] + [_fmt(v, digits) for v in row] for i, row in enumerate(mat)]


def build_report() -> None:
    ringkasan = _read_json(ROOT / "hasil" / "ringkasan.json")
    comp_rows = _read_csv(ROOT / "hasil" / "eksperimen" / "phase03" / "comparison_summary.csv")
    thresh_a = _read_csv(ROOT / "hasil" / "eksperimen" / "phase03" / "threshold_sensitivity.csv")
    thresh_b = _read_csv(ROOT / "hasil" / "eksperimen" / "phase03" / "threshold_common_users.csv")
    final_sel = _read_json(ROOT / "hasil" / "eksperimen" / "phase04" / "final_model_selection.json")
    audit = _read_json(SCRATCH_DIR / "phase04_audit_results.json")
    ease_inner = _read_csv(ROOT / "hasil" / "eksperimen" / "phase03" / "ease_inner_results.csv")
    knn_inner = _read_csv(ROOT / "hasil" / "eksperimen" / "phase03" / "itemknn_inner_results.csv")
    runtime_p3 = _read_json(ROOT / "hasil" / "eksperimen" / "phase03" / "runtime_summary.json")

    # Inner averages across 15 inner folds
    ease_inner_agg: dict[int, list[float]] = {}
    for r in ease_inner:
        ease_inner_agg.setdefault(int(float(r["lambda_reg"])), []).append(float(r["ndcg_at_10"]))
    knn_inner_agg: dict[int, list[float]] = {}
    for r in knn_inner:
        knn_inner_agg.setdefault(int(r["neighbor_count"]), []).append(float(r["ndcg_at_10"]))

    comp_map = {(r["configuration"], int(r["k"])): r for r in comp_rows}
    alg_labels = {
        "most_popular": "MostPopular",
        "item_knn_fixed": "Item-KNN Tetap (N=40)",
        "item_knn_tuned": "Item-KNN Tuned (Nested CV)",
        "ease_fixed": "EASE Tetap (λ=100)",
        "ease_tuned": "EASE Tuned (Nested CV)",
    }

    # Build comparison table rows
    tbl_comp_headers = ["Algoritma", "K", "Precision@K", "Recall@K", "nDCG@K", "Hit Rate@K"]
    tbl_comp_rows = []
    for k in (5, 10, 20):
        for alg in ("most_popular", "item_knn_fixed", "item_knn_tuned", "ease_fixed", "ease_tuned"):
            r = comp_map[(alg, k)]
            tbl_comp_rows.append(
                [
                    alg_labels[alg],
                    str(k),
                    f"{_fmt(r['precision_mean'])} ± {_fmt(r['precision_std'])}",
                    f"{_fmt(r['recall_mean'])} ± {_fmt(r['recall_std'])}",
                    f"{_fmt(r['ndcg_mean'])} ± {_fmt(r['ndcg_std'])}",
                    f"{_fmt(r['hit_rate_mean'])} ± {_fmt(r['hit_rate_std'])}",
                ]
            )

    tbl_thresh_a_headers = [
        "Ambang",
        "Algoritma",
        "Positif",
        "Pengguna/Fold (Ekskl.)",
        "Prec@10",
        "Rec@10",
        "nDCG@10",
        "HR@10",
    ]
    tbl_thresh_a_rows = [
        [
            f"≥ {r['threshold']}",
            r["algorithm_label"],
            _fmt_int(r["positive_interactions_total"]),
            f"{_fmt(r['evaluated_users_mean'], 1)} ({_fmt(r['excluded_users_mean'], 1)})",
            _fmt(r["precision_mean"]),
            _fmt(r["recall_mean"]),
            _fmt(r["ndcg_mean"]),
            _fmt(r["hit_rate_mean"]),
        ]
        for r in thresh_a
    ]

    tbl_thresh_b_headers = ["Ambang", "Algoritma", "Irisan Pengguna/Fold", "Prec@10", "Rec@10", "nDCG@10", "HR@10"]
    tbl_thresh_b_rows = [
        [
            f"≥ {r['threshold']}",
            r["algorithm_label"],
            _fmt(r["evaluated_users_mean"], 1),
            _fmt(r["precision_mean"]),
            _fmt(r["recall_mean"]),
            _fmt(r["ndcg_mean"]),
            _fmt(r["hit_rate_mean"]),
        ]
        for r in thresh_b
    ]

    # Final model selection table
    tbl_final_sel_headers = ["Kandidat λ", "Mean nDCG@10 (5-Fold CV)", "SD nDCG@10", "Mean Prec@10", "Mean HR@10"]
    tbl_final_sel_rows = []
    for c in final_sel["validation_results"]:
        tbl_final_sel_rows.append(
            [
                f"λ = {int(c['lambda_reg'])}",
                _fmt(c["ndcg_at_10_mean"]),
                _fmt(c["ndcg_at_10_std"]),
                _fmt(c["precision_at_10_mean"]),
                _fmt(c["hit_rate_at_10_mean"]),
            ]
        )

    # History buckets table (4.704 pasangan pengguna-fold)
    hb = ringkasan["history_buckets"]
    tbl_hb_headers = ["Kelompok Riwayat Positif Latih", "Pasangan Pengguna–Fold", "Precision@10", "Recall@10", "nDCG@10", "Hit Rate@10"]
    tbl_hb_rows = [
        [
            b["label"],
            _fmt_int(b["pairs"]),
            _fmt(b["ease_precision_at_10"]),
            _fmt(b["ease_recall_at_10"]),
            _fmt(b["ease_ndcg_at_10"]),
            _fmt(b["ease_hit_rate_at_10"]),
        ]
        for b in hb
    ]

    # Code extracts for Chapter IV
    code_fit_ease = """def fit_ease(X: np.ndarray, reg: float = 100.0) -> np.ndarray:
    G = X.T @ X
    identity = np.eye(G.shape[0], dtype=np.float64)
    P = np.linalg.solve(G + float(reg) * identity, identity)
    diag_p = np.diag(P)
    B = -P / diag_p[None, :]
    np.fill_diagonal(B, 0.0)
    return B"""

    code_rank = """def rank_candidates(scores: np.ndarray, seen_mask: np.ndarray,
                    item_ids: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    candidate_idx = np.flatnonzero(~seen_mask)
    order = np.lexsort((item_ids[candidate_idx], -scores[candidate_idx]))
    selected = candidate_idx[order[:limit]]
    return selected, scores[selected]"""

    code_api_route = """@app.get("/api/v1/users/{user_id}/recommendations", response_model=RecommendationResponse)
def get_recommendations(user_id: int, limit: int = Query(default=10, ge=1, le=50)):
    store = _get_store()
    if not store.has_user(user_id):
        raise HTTPException(status_code=404, detail=f"Pengguna #{user_id} tidak ditemukan.")
    return store.get_recommendations(user_id=user_id, limit=limit)"""

    # Manual 5x5 matrices from audit JSON
    m_ease = audit["ease_manual_5x5"]
    m_knn = audit["itemknn_manual_5x5"]
    ex_real = audit["real_fold1_user1_example"]

    # Verified APA 7th references with real clickable URLs
    references = [
        (
            "Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. Journal of Machine Learning Research, 11(70), 2079–2107. ",
            "https://jmlr.org/papers/v11/cawley10a.html",
        ),
        (
            "GroupLens Research. (1998). MovieLens 100K dataset documentation. University of Minnesota. ",
            "https://grouplens.org/datasets/movielens/100k/",
        ),
        (
            "Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. ACM Transactions on Interactive Intelligent Systems, 5(4), 1–19. ",
            "https://doi.org/10.1145/2827872",
        ),
        (
            "Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. Technometrics, 12(1), 55–67. ",
            "https://doi.org/10.1080/00401706.1970.10488634",
        ),
        (
            "Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. ACM Transactions on Information Systems, 20(4), 422–446. ",
            "https://doi.org/10.1145/582415.582418",
        ),
        (
            "Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. Proceedings of the 10th International Conference on World Wide Web (WWW '01), 285–295. ",
            "https://doi.org/10.1145/371920.372071",
        ),
        (
            "Steck, H. (2019). Embarrassingly shallow autoencoders for sparse data. The World Wide Web Conference (WWW '19), 3251–3257. ",
            "https://doi.org/10.1145/3308558.3313710",
        ),
        (
            "Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics, 7, Article 91. ",
            "https://doi.org/10.1186/1471-2105-7-91",
        ),
    ]

    # Exact unrounded final selection diff
    l200 = next(c["ndcg_at_10_mean"] for c in final_sel["validation_results"] if int(c["lambda_reg"]) == 200)
    l500 = next(c["ndcg_at_10_mean"] for c in final_sel["validation_results"] if int(c["lambda_reg"]) == 500)
    diff_200_500 = l200 - l500  # +0.0019271254742874722

    # --- BUILD DOCX ---
    doc = Document()
    _configure_docx(doc)

    # COVER (Confirmed member only, NO placeholder rows 02/03, keep DRAF)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    r = p.add_run("DRAF LAPORAN TUGAS KELOMPOK CLO 2\nSISTEM PEMBERI REKOMENDASI")
    r.bold = True
    r.font.size = Pt(13)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(28)
    r = p.add_run(
        "Sistem Rekomendasi Film Menggunakan Model-Based Collaborative Filtering EASE pada Dataset MovieLens 100K"
    )
    r.bold = True
    r.font.size = Pt(16)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    r = p.add_run("Aplikasi: LAYAR (Layanan Rekomendasi Film Berbasis EASE)")
    r.italic = True
    r.font.size = Pt(12)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(26)
    r = p.add_run("Disusun Oleh:")
    r.bold = True

    _add_table(
        doc,
        ["Nama Anggota", "NIM"],
        [["", ""], ["", ""], ["", ""]],
    )

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    r = p.add_run("Nomor Kelompok:")
    r.italic = True
    r.font.size = Pt(10.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(54)
    r = p.add_run(
        "PROGRAM STUDI S1 INFORMATIKA\n"
        "FAKULTAS INFORMATIKA\n"
        "TELKOM UNIVERSITY PURWOKERTO\n"
        "2026"
    )
    r.bold = True
    r.font.size = Pt(12)
    doc.add_page_break()

    # RINGKASAN
    _add_heading(doc, "RINGKASAN", level=1)
    doc.add_paragraph(
        "Laporan ini menyajikan perancangan, implementasi, dan evaluasi sistem rekomendasi film LAYAR "
        "menggunakan metode model-based collaborative filtering non-matrix factorization, yaitu "
        "Embarrassingly Shallow Autoencoders (EASE, Steck 2019), pada dataset MovieLens 100K. "
        "Pembersihan deterministik atas 100.000 rating mentah menghasilkan 99.684 interaksi bersih "
        "yang mencakup 943 pengguna dan 1.663 film kanonik, dengan 55.198 interaksi positif pada "
        "ambang rating ≥ 4 (kepadatan 3,52%). Seluruh film yang pernah dinilai pengguna (rating 1–5) "
        "dicatat dalam matriks Seen untuk menyaring judul yang telah ditonton tanpa menghapus sinyal negatif."
    )
    doc.add_paragraph(
        "Laporan ini memisahkan secara eksplisit tiga konteks pemodelan agar interpretasi tetap akurat: "
        "(1) baseline historis tetap λ = 100 pada validasi silang 5-fold (nDCG@10 = 0,3644; "
        "Hit Rate@10 = 0,8627; Precision@10 = 0,2572; Recall@10 = 0,2840), yang menjadi konfigurasi bawaan "
        "API lokal; (2) evaluasi Nested Cross-Validation 5×3 dengan kandidat λ ∈ {10, 50, 100, 200, 500, 1000}, "
        "di mana validasi internal memilih λ = 500 pada kelima fold luar dan menghasilkan rata-rata uji luar "
        "nDCG@10 = 0,3722 dan Hit Rate@10 = 0,8710, mengungguli Item-KNN Tuned (nDCG@10 = 0,3368) dan "
        "MostPopular (nDCG@10 = 0,1759); serta (3) seleksi model demonstrasi akhir melalui 5-fold CV pada "
        "seluruh data pengembangan (seed = 142) yang memilih λ = 200 dengan skor seleksi internal "
        "nDCG@10 = 0,3733 (unggul tipis sekitar 0,0019 di atas λ = 500 sebesar 0,3714). Karena ukuran data "
        "latih, komposisi fold, dan seed berubah bersamaan antara kedua protokol, perbedaan kandidat terpilih "
        "tidak disimpulkan secara kausal, dan skor seleksi 0,3733 tidak diperlakukan sebagai skor uji independen "
        "model 100% data."
    )
    doc.add_paragraph(
        "Aplikasi web LAYAR (FastAPI + Next.js App Router) menyediakan antarmuka empat tampilan "
        "(Temukan, Riwayat, Profil Selera, Evaluasi), penjelasan kontribusi bertanda per film secara eksak, "
        "fallback MostPopular untuk pengguna tanpa rating positif (ID 685), pelaporan parameter λ aktif secara "
        "jujur dari endpoint /health, serta mode lokal offline bawaan dengan integrasi opsional Supabase dan TMDB."
    )

    # DAFTAR ISI / GAMBAR / TABEL
    _add_heading(doc, "DAFTAR ISI", level=1)
    toc_lines = [
        "RINGKASAN",
        "DAFTAR GAMBAR & DAFTAR TABEL",
        "BAB I PENDAHULUAN (1.1 Latar Belakang · 1.2 Rumusan Masalah · 1.3 Tujuan · 1.4 Manfaat · 1.5 Batasan Masalah)",
        "BAB II LANDASAN TEORI (2.1–2.6 Collaborative Filtering, EASE, Pembanding, Validasi Silang & Metrik Top-N)",
        "BAB III METODOLOGI DAN PERANCANGAN (3.1–3.7 Dataset, Matriks X/Seen, EASE, Arsitektur, Evaluasi & Seleksi Model)",
        "BAB IV IMPLEMENTASI SISTEM (4.1–4.7 Alur End-to-End, Cuplikan Kode, Mode Lokal vs Opsional & Bukti Antarmuka)",
        "BAB V HASIL DAN PEMBAHASAN (5.1–5.9 Data, Multi-K, Nested CV, Sensitivitas Ambang, Riwayat, Waktu & Keterbatasan)",
        "BAB VI PENUTUP (6.1 Kesimpulan · 6.2 Saran)",
        "DAFTAR PUSTAKA",
        "LAMPIRAN (A. Tautan Kode Sumber & Reproduksi · B. Contoh Manual Lengkap 5×5 EASE & Item-KNN · C. Contoh Evaluasi Nyata Fold 1 Pengguna #1)",
    ]
    for line in toc_lines:
        doc.add_paragraph(line, style="List Bullet")

    # BAB I
    doc.add_page_break()
    _add_heading(doc, "BAB I PENDAHULUAN", level=1)
    _add_heading(doc, "1.1 Latar Belakang", level=2)
    doc.add_paragraph(
        "Pertumbuhan katalog film digital menuntut sistem rekomendasi yang mampu menyaring ribuan judul "
        "menjadi daftar Top-N yang relevan bagi setiap pengguna. Pendekatan collaborative filtering memanfaatkan "
        "pola interaksi bersama antar pengguna tanpa bergantung pada metadata konten. Pada tugas kelompok CLO 2 "
        "mata kuliah Sistem Pemberi Rekomendasi, diperlukan metode model-based collaborative filtering di luar "
        "keluarga matrix factorization (MF) yang disertai evaluasi lintas fold yang sahih serta antarmuka "
        "pengguna untuk memasukkan ID pengguna aktif dan meninjau hasil rekomendasi."
    )
    doc.add_paragraph(
        "Metode Embarrassingly Shallow Autoencoders (EASE) yang diperkenalkan oleh Steck (2019) memenuhi "
        "persyaratan tersebut secara langsung. EASE mempelajari matriks bobot linear antarfilm melalui optimisasi "
        "kuadrat terkecil terregularisasi L2 dengan kendala diagonal nol dalam bentuk tertutup, tanpa ruang faktor "
        "laten maupun iterasi gradien. Proyek LAYAR mengimplementasikan EASE secara penuh pada dataset MovieLens 100K, "
        "membandingkannya terhadap baseline non-personalisasi MostPopular serta baseline memory-based terpersonalisasi "
        "Item-KNN kosinus, dan melengkapinya dengan Nested Cross-Validation serta analisis sensitivitas ambang rating."
    )

    _add_heading(doc, "1.2 Rumusan Masalah", level=2)
    for item in [
        "Bagaimana merancang dan mengimplementasikan pipeline pembersihan data, matriks interaksi biner X, matriks penyaringan Seen, serta pelatihan model EASE secara deterministik pada dataset MovieLens 100K?",
        "Bagaimana kinerja EASE dibanding baseline non-personalisasi MostPopular dan baseline memory-based Item-KNN pada panjang daftar rekomendasi K = 5, 10, dan 20?",
        "Bagaimana pengaruh parameter regularisasi λ pada EASE dan ukuran ketetanggaan N pada Item-KNN melalui protokol Nested Cross-Validation 5×3 tanpa kebocoran data uji?",
        "Bagaimana perubahan ambang rating positif (≥ 3, ≥ 4, ≥ 5) memengaruhi metrik peringkat serta cakupan populasi pengguna yang layak dievaluasi?",
        "Bagaimana menyajikan rekomendasi, penjelasan kontribusi bertanda, fallback pengguna tanpa rating positif, dan pelaporan konfigurasi model aktif secara jujur dalam aplikasi web?",
    ]:
        doc.add_paragraph(item, style="List Number")

    _add_heading(doc, "1.3 Tujuan dan Manfaat", level=2)
    doc.add_paragraph(
        "Tujuan penelitian ini adalah membangun sistem rekomendasi film LAYAR berbasis EASE yang terverifikasi "
        "secara matematis, bebas kebocoran data, dan mudah didemonstrasikan secara lokal. Secara akademik, proyek "
        "ini mendokumentasikan perbandingan objektif antara metode model-based (EASE), memory-based (Item-KNN), "
        "dan non-personalisasi (MostPopular) beserta prosedur seleksi model akhir yang transparan."
    )

    _add_heading(doc, "1.4 Batasan Masalah", level=2)
    doc.add_paragraph(
        "Eksperimen terbatas pada dataset MovieLens 100K historis (1997–1998) dengan 943 pengguna dan 1.663 film "
        "kanonik. Evaluasi bersifat offline menggunakan partisi 5-fold acak terstratifikasi per pengguna, bukan "
        "partisi kronologis (temporal split) maupun uji daring (online A/B testing). Metadata eksternal TMDB "
        "hanya bersifat opsional untuk tampilan visual dan tidak pernah digunakan dalam perhitungan skor."
    )

    # BAB II
    doc.add_page_break()
    _add_heading(doc, "BAB II LANDASAN TEORI", level=1)
    _add_heading(doc, "2.1 Sistem Rekomendasi dan Collaborative Filtering", level=2)
    doc.add_paragraph(
        "Sistem rekomendasi memprediksi minat pengguna terhadap item yang belum pernah diakses berdasarkan jejak "
        "interaksi historis. Collaborative filtering dibagi menjadi dua paradigma utama: memory-based yang "
        "menghitung kemiripan langsung antar pengguna atau antar item dari matriks interaksi (Sarwar et al., 2001), "
        "dan model-based yang mengoptimalkan parameter model global dari data latih untuk menghasilkan skor inferensi."
    )

    _add_heading(doc, "2.2 Embarrassingly Shallow Autoencoders (EASE)", level=2)
    doc.add_paragraph(
        "EASE (Steck, 2019) adalah model autoencoder linear dangkal tanpa faktor laten yang meminimalkan galat "
        "rekonstruksi kuadrat terkecil dengan penalti regularisasi L2 (Hoerl & Kennard, 1970) dan kendala diagonal nol:"
    )
    _add_equation(doc, "min_B  ||X − X B||_F² + λ ||B||_F²    dengan syarat   diag(B) = 0", "2.1")
    doc.add_paragraph(
        "Kendala diag(B) = 0 mencegah solusi trivial B = I di mana setiap film sekadar menyalin dirinya sendiri. "
        "Dengan pengali Lagrange, diperoleh solusi bentuk tertutup eksak menggunakan matriks Gram G = XᵀX:"
    )
    _add_equation(doc, "P = (XᵀX + λI)⁻¹", "2.2")
    _add_equation(doc, "B_ij = −P_ij / P_jj   (untuk i ≠ j),   dan   B_jj = 0", "2.3")
    doc.add_paragraph(
        "Dalam implementasi numerik, P diperoleh dengan menyelesaikan sistem persamaan linear (G + λI) P = I "
        "menggunakan np.linalg.solve dalam presisi float64, yang setara secara matematis dengan invers matriks "
        "namun lebih stabil secara komputasi. Skor peringkat untuk pengguna u dihitung melalui perkalian linear "
        "s_u = X[u] · B. Karena tidak memakai aktivasi sigmoid atau softmax, skor EASE dapat bernilai negatif "
        "atau melebihi 1 dan hanya merepresentasikan urutan preferensi relatif, bukan probabilitas."
    )

    _add_heading(doc, "2.3 Pembanding MostPopular dan Item-KNN Kosinus", level=2)
    doc.add_paragraph(
        "MostPopular mengurutkan kandidat film berdasarkan jumlah pengguna unik yang memberikan rating positif "
        "(≥ 4) pada data latih. Sementara itu, Item-KNN berbasis kosinus (Sarwar et al., 2001) menghitung "
        "kemiripan berpasangan dari matriks ko-okurensi C = XᵀX:"
    )
    _add_equation(doc, "S_ij = C_ij / √(C_ii · C_jj)   (jika penyebut > 0, selain itu 0),   S_ii = 0", "2.4")
    doc.add_paragraph(
        "Untuk setiap film target j, hanya N tetangga dengan kemiripan positif terbesar yang dipertahankan "
        "pada kolom W[:, j], dengan pemutusan seri deterministik berdasarkan ID film kanonik menaik. "
        "Skor kandidat pengguna u adalah penjumlahan berbobot s_u = X[u] · W."
    )

    _add_heading(doc, "2.4 Validasi Silang dan Nested Cross-Validation", level=2)
    doc.add_paragraph(
        "Evaluasi pemilihan hiperparameter secara langsung pada fold uji yang sama menimbulkan bias seleksi "
        "optimistis (Varma & Simon, 2006; Cawley & Talbot, 2010). Oleh karena itu, proyek ini menerapkan "
        "Nested Cross-Validation 5×3: lima fold luar dipakai eksklusif untuk mengukur kinerja akhir, sedangkan "
        "tiga fold internal di dalam setiap data latih luar dipakai untuk memilih kandidat λ atau N terbaik "
        "berdasarkan rata-rata nDCG@10."
    )

    _add_heading(doc, "2.5 Metrik Evaluasi Peringkat Top-N", level=2)
    doc.add_paragraph(
        "Untuk setiap pengguna layak u dengan himpunan item uji relevan R_u (|R_u| > 0) dan daftar peringkat "
        "Top-K (y_1, ..., y_K) dengan relevansi biner rel_i ∈ {0, 1}:"
    )
    _add_equation(doc, "Precision@K = (1 / K) · Σ_{i=1..K} rel_i", "2.5")
    _add_equation(doc, "Recall@K = (1 / |R_u|) · Σ_{i=1..K} rel_i", "2.6")
    _add_equation(doc, "Hit Rate@K = 1 jika Σ_{i=1..K} rel_i > 0, selain itu 0", "2.7")
    _add_equation(doc, "DCG@K = Σ_{i=1..K} rel_i / log₂(i + 1),   IDCG@K = Σ_{i=1..min(K, |R_u|)} 1 / log₂(i + 1)", "2.8")
    _add_equation(doc, "nDCG@K = DCG@K / IDCG@K", "2.9")
    doc.add_paragraph(
        "Rata-rata metrik dihitung secara aritmetika pada seluruh pengguna layak di tiap fold, kemudian "
        "diagregasikan tanpa bobot lintas 5 fold beserta simpangan baku sampel (ddof = 1) (Järvelin & Kekäläinen, 2002)."
    )

    # BAB III
    doc.add_page_break()
    _add_heading(doc, "BAB III METODOLOGI DAN PERANCANGAN", level=1)
    _add_heading(doc, "3.1 Sumber Dataset dan Pembersihan Deterministik", level=2)
    doc.add_paragraph(
        "Dataset MovieLens 100K (GroupLens, 1998; Harper & Konstan, 2015) terdiri atas 100.000 rating bintang 1–5 "
        "dari 943 pengguna terhadap 1.682 entri judul mentah. Pembersihan pada ml/data.py menghapus 9 rating pada "
        "judul 'unknown' (ID 267), lalu menggabungkan 18 kelompok duplikat (judul, tahun) eksak ke ID terkecil "
        "sebagai ID kanonik. Jika satu pengguna menilai film kanonik lebih dari sekali, sistem mempertahankan "
        "timestamp terbaru (seri diputus dengan ID asli terkecil), menghapus 307 rating ganda hingga diperoleh "
        "99.684 interaksi bersih dan 1.663 film kanonik."
    )
    _add_figure(
        doc,
        FINAL_DIR / "diagrams" / "02_preprocessing_workflow.png",
        "Gambar 3.1 Alur pembersihan deterministik dataset MovieLens 100K.",
        width_in=5.5,
    )

    _add_heading(doc, "3.2 Pembentukan Matriks X, Matriks Seen, dan Arsitektur Sistem", level=2)
    doc.add_paragraph(
        "Interaksi bersih dipetakan menjadi matriks biner X (943 × 1.663, float64) yang bernilai 1,0 untuk rating "
        "4–5 (55.198 interaksi positif, kepadatan 3,52%) dan 0,0 untuk lainnya. Secara terpisah, matriks boolean "
        "Seen (943 × 1.663) menandai seluruh 99.684 rating (1–5) agar film yang sudah dinilai tidak direkomendasikan "
        "kembali. Arsitektur sistem terdiri atas lapisan ML offline (ml/), REST API FastAPI (apps/api/), dan "
        "antarmuka Next.js App Router (apps/web/) yang berkomunikasi melalui kontrak JSON tervalidasi."
    )
    _add_figure(
        doc,
        FINAL_DIR / "diagrams" / "01_system_architecture.png",
        "Gambar 3.2 Arsitektur sistem LAYAR (pipeline ML offline, API FastAPI, antarmuka web, dan integrasi opsional).",
        width_in=5.5,
    )

    _add_heading(doc, "3.3 Rancangan Evaluasi, Anti-Kebocoran, dan Tiga Konteks Model", level=2)
    doc.add_paragraph(
        "Pembagian 5 fold luar menggunakan seed = 42 dengan stratifikasi per pengguna terpisah antara rating 4–5 "
        "dan rating 1–3, menghasilkan sidik jari SHA-256 keanggotaan fold tetap "
        "b88eb63307f1bf7f9b18994b874821b36b1788103d5c9b8c5685207b5fd6359b. Seluruh matriks X, Seen, bobot EASE, "
        "kemiripan Item-KNN, dan popularitas dibangun ulang murni dari data latih tiap fold. Tidak digunakan "
        "negative sampling: setiap model mengurutkan seluruh katalog di luar Seen latih."
    )
    _add_figure(
        doc,
        FINAL_DIR / "diagrams" / "05_nested_cv_workflow.png",
        "Gambar 3.3 Protokol Nested Cross-Validation 5×3 dan isolasi data uji luar.",
        width_in=5.5,
    )
    doc.add_paragraph(
        "Tiga konteks model dipisahkan secara tegas di seluruh eksperimen dan aplikasi: "
        "(1) Baseline historis tetap λ = 100 (5-fold CV acuan dan default artefak ml/artifacts/); "
        "(2) Nested CV 5×3 Fase 03 (memilih λ = 500 pada 5/5 fold luar untuk mengukur prosedur tuning); serta "
        "(3) Seleksi model akhir Fase 04 melalui 5-fold CV internal pada 100% data pengembangan (seed = 142) "
        "yang memilih λ = 200 untuk artefak demonstrasi terisolasi ml/artifacts/final/."
    )

    # BAB IV (Expanded per Phase 04B)
    doc.add_page_break()
    _add_heading(doc, "BAB IV IMPLEMENTASI SISTEM", level=1)
    _add_heading(doc, "4.1 Alur Eksekusi End-to-End dari Input ID hingga UI", level=2)
    doc.add_paragraph(
        "Permintaan rekomendasi mengalir melalui lima tahap terukur dari antarmuka hingga mesin inferensi:"
    )
    for step in [
        "1. Input pengguna & penjaga balapan permintaan (apps/web/src/components/LayarApp.tsx): saat pengguna memasukkan ID (1–943) dan memilih limit (5, 10, atau 20), fungsi fetchRecommendations membatalkan permintaan lama melalui AbortController serta mencocokkan penghitung urutan recRequestSeqRef agar respons lambat tidak menimpa hasil terbaru.",
        "2. Validasi rute & kontrak HTTP (apps/api/main.py): endpoint GET /api/v1/users/{user_id}/recommendations memvalidasi batas limit (1–50) melalui FastAPI Query dan mengembalikan status HTTP 404 apabila ID tidak terdaftar (misalnya ID 9999). Endpoint /health mengekspos parameter lambda_reg, data_mode, dan model_version yang benar-benar aktif.",
        "3. Pemuatan artefak terverifikasi (apps/api/store.py & ml/artifacts.py): saat startup, LocalDataStore memuat artefak .npz dan manifest.json dari ml/artifacts/ (bawaan λ = 100) atau direktori pada variabel lingkungan LAYAR_ARTIFACTS_DIR (misalnya ml/artifacts/final untuk λ = 200). Fungsi load_artifacts menolak berkas yang tidak cocok hash SHA-256, dimensi, atau diagonal nol B, tanpa menggunakan pickle.",
        "4. Penyaringan kandidat, pemeringkatan, dan penjelasan (ml/model.py): recommend_for_user memeriksa apakah jumlah rating positif pengguna > 0. Jika ya, dihitung scores = X[u] @ B; jika 0 (contoh: ID 685), dipakai fallback MostPopular. Selanjutnya rank_candidates menyaring ~seen[u] dan mengurutkan skor menurun dengan pemutus seri canonical_movie_id menaik. Endpoint GET /api/v1/users/{user_id}/explain/{movie_id} memanggil explain_recommendation untuk menguraikan kontribusi bertanda X[u, i] · B[i, j].",
        "5. Penyajian antarmuka & transparansi parameter (LayarApp.tsx, ExplanationModal.tsx, EvaluationView.tsx): label λ aktif pada footer, dialog penjelasan, dan tab Evaluasi dibaca langsung dari /health. Saat memuat ditampilkan status netral; saat gagal ditampilkan 'Parameter model belum tersedia' tanpa menebak nilai λ = 100; jika sumber metadata tidak sinkron ditampilkan peringatan eksplisit.",
    ]:
        doc.add_paragraph(step)

    _add_heading(doc, "4.2 Cuplikan Kode Inti", level=2)
    _add_code_block(doc, "Cuplikan 4.1 Pelatihan bentuk tertutup EASE (ml/model.py::fit_ease)", code_fit_ease)
    _add_code_block(doc, "Cuplikan 4.2 Penyaringan Seen dan pemutus seri deterministik (ml/model.py::rank_candidates)", code_rank)
    _add_code_block(doc, "Cuplikan 4.3 Validasi ID pengguna dan penyajian rekomendasi (apps/api/main.py)", code_api_route)

    _add_heading(doc, "4.3 Pemisahan Mode Lokal Bawaan dan Integrasi Opsional", level=2)
    doc.add_paragraph(
        "Secara bawaan, LAYAR berjalan pada LAYAR_DATA_MODE=local yang sepenuhnya offline menggunakan artefak "
        "lokal tanpa ketergantungan jaringan eksternal. Integrasi basis data Supabase (LAYAR_DATA_MODE=supabase "
        "melalui apps/api/supabase_store.py dan migrasi 9 tabel supabase/migrations/0001_init_layar.sql) serta "
        "pengayaan poster TMDB (ml/tmdb.py) bersifat opsional. Apabila poster TMDB tidak tersedia, komponen "
        "PosterArtwork menampilkan kartu tipografi monokrom bawaan tanpa mengganggu skor maupun urutan rekomendasi."
    )

    _add_heading(doc, "4.4 Bukti Antarmuka Aktual pada Model Akhir (λ = 200)", level=2)
    doc.add_paragraph(
        "Seluruh tangkapan layar berikut direkam langsung dari server lokal aktif dengan konfigurasi model "
        "demonstrasi akhir (LAYAR_DATA_MODE=local, LAYAR_ARTIFACTS_DIR=ml/artifacts/final, λ = 200). "
        "Sebagai pembanding, pada baseline historis λ = 100, Pengguna #1 juga menempatkan Schindler's List "
        "di peringkat #1 dengan skor 0,4767 (vs 0,5670 pada λ = 200) dan Pengguna #42 menempatkan The Rock "
        "di peringkat #1 dengan skor 0,6285 (vs 0,6849 pada λ = 200)."
    )
    ss_dir = RELEASE_DIR / "screenshots"
    _add_figure(
        doc,
        ss_dir / "02-user-1-final-lambda200.png",
        "Gambar 4.1 Halaman Temukan untuk Pengguna #1 pada model akhir EASE (λ = 200): Schindler's List (#1, skor 0,5670), 270 film dinilai disaring, 161 positif.",
        width_in=5.3,
    )
    _add_figure(
        doc,
        ss_dir / "04-penjelasan-user-42-final-lambda200.png",
        "Gambar 4.2 Dialog penjelasan 'Kenapa film ini?' untuk Pengguna #42 → The Rock pada model akhir EASE (λ = 200): skor 0,6849 = +0,9822 (68 positif) − 0,2973 (47 negatif).",
        width_in=5.3,
    )
    _add_figure(
        doc,
        ss_dir / "05-fallback-user-685.png",
        "Gambar 4.3 Penanganan pengguna tanpa rating positif (Pengguna #685, 20 film dinilai, 0 positif): sistem beralih ke fallback MostPopular (Star Wars, 501 penyuka) tanpa klaim personalisasi.",
        width_in=5.3,
    )
    doc.add_paragraph(
        "Pengguna #685 membuktikan mekanisme fallback jujur: karena vektor biner X[685] bernilai nol seluruhnya, "
        "sistem tidak memaksakan skor EASE seragam nol melainkan menyajikan film terpopuler di katalog sambil "
        "tetap menyaring 20 judul yang sudah dinilai. Sementara itu, masukan ID tidak valid (9999) menghasilkan "
        "pesan galat HTTP 404 yang jelas dan langsung mengosongkan daftar rekomendasi lama."
    )
    _add_figure(
        doc,
        ss_dir / "07-evaluasi-baseline.png",
        "Gambar 4.4 Tab Evaluasi menampilkan ringkasan 5-fold baseline historis (λ = 100), pembanding Multi-K, dan status model aktif yang terpisah jelas.",
        width_in=5.3,
    )
    _add_figure(
        doc,
        ss_dir / "08-evaluasi-threshold.png",
        "Gambar 4.5 Sub-tab Sensitivitas Ambang Rating (≥ 3, ≥ 4, ≥ 5) beserta tabel pengaruh panjang riwayat (4.704 pasangan pengguna–fold).",
        width_in=5.3,
    )

    # BAB V (Expanded per Phase 04B)
    doc.add_page_break()
    _add_heading(doc, "BAB V HASIL DAN PEMBAHASAN", level=1)
    _add_heading(doc, "5.1 Perbandingan Lima Konfigurasi pada K = 5, 10, dan 20", level=2)
    doc.add_paragraph(
        "Seluruh 60 nilai agregat (5 konfigurasi × 3 panjang daftar × 4 metrik) beserta simpangan baku sampel "
        "(ddof = 1) telah direkonsiliasi ulang langsung dari 300 nilai per-fold pada "
        "hasil/eksperimen/phase03/outer_metrics_per_fold.csv dengan selisih 0,0. Tabel 5.1 merangkum kinerja "
        "evaluasi luar pada 5 fold yang identik."
    )
    _add_table(
        doc,
        tbl_comp_headers,
        tbl_comp_rows,
        caption="Tabel 5.1 Ringkasan evaluasi 5-fold luar (rata-rata ± SD sampel, ddof = 1) pada K = 5, 10, dan 20.",
    )
    doc.add_paragraph(
        "Hasil pada Tabel 5.1 memperlihatkan tiga pola utama. Pertama, personalisasi memberi lompatan besar "
        "dibanding baseline non-personalisasi: pada K = 10, Item-KNN Tetap (N = 40) meningkatkan nDCG@10 dari "
        "0,1759 (MostPopular) menjadi 0,3230 (+83,61% relatif), sementara EASE Tetap (λ = 100) mencapai 0,3644 "
        "(+107,13% relatif terhadap MostPopular dan +12,82% di atas Item-KNN Tetap). Kedua, penyetelan melalui "
        "Nested CV 5×3 meningkatkan kinerja uji luar kedua metode terpersonalisasi: EASE Tuned naik menjadi "
        "nDCG@10 = 0,3722 (+0,0078 absolut atau +2,15% relatif atas EASE Tetap) dan Item-KNN Tuned naik menjadi "
        "0,3368 (+0,0138 absolut atau +4,27% relatif atas Item-KNN Tetap). Meski selisih menyempit, EASE Tuned "
        "tetap mengungguli Item-KNN Tuned sebesar +0,0354 (+10,51% relatif) pada nDCG@10."
    )
    doc.add_paragraph(
        "Ketiga, perilaku lintas K = 5, 10, dan 20 mencerminkan trade-off fundamental daftar Top-N. Karena daftar "
        "Top-5 adalah awalan Top-10 dan Top-10 adalah awalan Top-20, Recall@K dan Hit Rate@K meningkat monoton "
        "pada seluruh model (pada EASE Tetap: Recall naik 0,1895 → 0,2840 → 0,3983; Hit Rate naik 0,7728 → "
        "0,8627 → 0,9281). Sebaliknya, Precision@K turun (0,3210 → 0,2572 → 0,1935) karena penyebut K bertambah "
        "lebih cepat dibanding tambahan hit di posisi bawah. Pola non-monoton pada nDCG@K (0,3732 → 0,3644 → 0,3764) "
        "terjadi karena IDCG@K mencapai plafon min(K, |R_u|) bagi pengguna dengan sedikit film relevan, sehingga "
        "hit tambahan di peringkat 11–20 menaikkan DCG tanpa menaikkan penyebut IDCG."
    )
    doc.add_paragraph(
        "Penting pula memisahkan metrik tingkat film dan tingkat pengguna: Precision@10 sebesar 25,72% berarti "
        "rata-rata ~2,57 dari 10 film yang direkomendasikan relevan, sedangkan Hit Rate@10 sebesar 86,27% "
        "berarti 86,27% pengguna memperoleh minimal satu film relevan di dalam daftar 10 besar. Hit Rate tidak "
        "boleh ditafsirkan sebagai akurasi klasifikasi keseluruhan."
    )
    _add_figure(
        doc,
        ROOT / "hasil" / "eksperimen" / "phase03" / "fixed_vs_tuned_comparison.png",
        "Gambar 5.1 Perbandingan lima konfigurasi (tetap vs tuned) pada K = 10 berdasarkan 5-fold uji luar.",
        width_in=5.3,
    )

    _add_heading(doc, "5.2 Analisis Regularisasi EASE, Tetangga Item-KNN, dan Seleksi Model Akhir", level=2)
    doc.add_paragraph(
        "Pada validasi internal 3-fold di dalam Nested CV 5×3 (90 evaluasi internal per metode), kandidat EASE "
        "λ = 500 memperoleh rata-rata nDCG@10 internal tertinggi (0,2817) dan terpilih konsisten pada 5 dari 5 "
        "fold luar. Untuk Item-KNN, N = 100 memperoleh rata-rata nDCG@10 internal tertinggi (0,2518) pada 5/5 "
        "fold luar. Secara metodologis, kurva validasi saja tidak membuktikan overfitting pada λ = 10 maupun "
        "underfitting pada λ = 1000; kesimpulan yang sah adalah λ = 500 merupakan kandidat terbaik di antara "
        "grid yang diuji pada protokol 5×3. Demikian pula, N = 100 berada tepat pada batas atas grid kandidat "
        "[10, 20, 40, 60, 80, 100], sehingga tidak boleh diklaim sebagai optimum global Item-KNN."
    )
    _add_figure(
        doc,
        ROOT / "hasil" / "eksperimen" / "phase03" / "ease_lambda_validation.png",
        "Gambar 5.2 Profil rata-rata nDCG@10 validasi internal EASE pada kandidat λ (Nested CV 5×3).",
        width_in=5.1,
    )
    _add_figure(
        doc,
        ROOT / "hasil" / "eksperimen" / "phase03" / "itemknn_neighbor_validation.png",
        "Gambar 5.3 Profil rata-rata nDCG@10 validasi internal Item-KNN (N = 100 merupakan batas atas grid uji).",
        width_in=5.1,
    )
    doc.add_paragraph(
        "Untuk memilih parameter model demonstrasi akhir pada 100% data pengembangan bersih tanpa menyentuh skor "
        "uji luar, dijalankan 5-fold CV internal terpisah (seed = 142, ml/select_final_model.py). Tabel 5.2 "
        "menunjukkan bahwa kandidat λ = 200 mencapai rata-rata nDCG@10 = 0,3733 (tepatnya 0,37330986), unggul "
        f"tipis sekitar {_fmt(diff_200_500, 4)} (+{_fmt(diff_200_500, 6)}) dibanding λ = 500 (0,37138274). "
        "Karena ukuran data latih (~53% vs ~80%), komposisi fold, dan seed acak (42 + f vs 142) semuanya "
        "berubah bersamaan antara protokol 5×3 dan 5-fold penuh, kedua protokol ini tidak menetapkan penyebab "
        "kausal mengapa nilai terpilih bergeser dari 500 ke 200. Skor 0,3733 merupakan skor seleksi internal, "
        "bukan skor uji independen bagi model final yang dilatih pada seluruh 99.684 interaksi."
    )
    _add_table(
        doc,
        tbl_final_sel_headers,
        tbl_final_sel_rows,
        caption="Tabel 5.2 Hasil seleksi model akhir 5-fold CV pada seluruh data pengembangan (seed = 142).",
    )

    _add_heading(doc, "5.3 Sensitivitas Ambang Rating Positif dan Populasi Irisan Pengguna", level=2)
    doc.add_paragraph(
        "Mengubah ambang rating positif (≥ 3, ≥ 4, ≥ 5) mengubah definisi relevansi itu sendiri sekaligus "
        "mengubah jumlah pengguna yang memiliki minimal satu film relevan pada data uji. Pada ambang ≥ 3 "
        "(82.264 interaksi positif), rata-rata 942,6 pengguna/fold layak dievaluasi; pada ≥ 4 (55.198 positif), "
        "940,8 pengguna/fold; sedangkan pada ≥ 5 (21.140 positif), sebanyak 133,2 pengguna/fold tersisih (total "
        "666 pasangan pengguna–fold tersisih dan 39 fallback cold-start), menyisakan 809,8 pengguna/fold."
    )
    _add_table(
        doc,
        tbl_thresh_a_headers,
        tbl_thresh_a_rows,
        caption="Tabel 5.3 Analisis A — Sensitivitas ambang rating pada seluruh pengguna layak tiap ambang (K = 10).",
    )
    _add_table(
        doc,
        tbl_thresh_b_headers,
        tbl_thresh_b_rows,
        caption="Tabel 5.4 Analisis B — Sensitivitas ambang pada irisan pengguna yang sama (809,8 pengguna/fold, K = 10).",
    )
    doc.add_paragraph(
        "Membandingkan Analisis A dan B memisahkan efek pergeseran populasi dari perubahan definisi relevansi. "
        "Pada ambang ≥ 4, membatasi evaluasi pada 809,8 pengguna irisan menaikkan nDCG@10 EASE dari 0,3644 ke "
        "0,3781 karena pengguna yang sering memberi bintang 5 cenderung memiliki riwayat lebih padat. Meskipun "
        "ambang ≥ 3 menghasilkan angka numerik tertinggi (0,4131), ambang tersebut tidak dipilih karena rating "
        "bintang 3 bersifat netral; ambang ≥ 4 dipertahankan sebagai definisi operasional preferensi positif."
    )

    _add_heading(doc, "5.4 Pengaruh Panjang Riwayat dan Waktu Komputasi", level=2)
    doc.add_paragraph(
        "Tabel 5.5 mengelompokkan 4.704 pasangan pengguna–fold (bukan 4.704 pengguna unik, melainkan akumulasi "
        "940,8 pengguna layak × 5 fold pada baseline λ = 100) berdasarkan jumlah film positif pada data latih. "
        "Kelompok aktif (50+) mencapai Precision@10 = 44,76% dan Hit Rate@10 = 98,68%, namun Recall@10 turun ke "
        "19,48% karena daftar berisi 10 judul secara matematis hanya dapat mencakup sebagian kecil dari puluhan "
        "film positif uji mereka. Dari sisi komputasi (AMD Ryzen 5 5600U, 16 GB RAM, maksimum 4 thread BLAS), "
        f"keseluruhan pipeline Fase 03 (180 evaluasi internal + 5 fold luar + sensitivitas ambang) selesai dalam "
        f"{_fmt(runtime_p3['total_elapsed_seconds'], 2)} detik (~0,30 detik per fit EASE)."
    )
    _add_table(
        doc,
        tbl_hb_headers,
        tbl_hb_rows,
        caption="Tabel 5.5 Pengaruh panjang riwayat positif latih pada 4.704 pasangan pengguna–fold (baseline λ = 100).",
    )

    _add_heading(doc, "5.5 Keterbatasan Penelitian", level=2)
    doc.add_paragraph(
        "Penelitian ini memiliki beberapa keterbatasan yang perlu dicatat secara terbuka: (1) seluruh perbandingan "
        "antar model dilaporkan secara deskriptif (rata-rata ± SD sampel) tanpa klaim signifikansi statistik formal "
        "karena 5 fold validasi silang memiliki data latih yang saling tumpang tindih; (2) hasil 5 fold luar "
        "baseline historis telah diamati pada fase sebelumnya sehingga tidak dapat diklaim sebagai set uji eksternal "
        "yang sepenuhnya tak pernah dilihat; (3) partisi bersifat acak terstratifikasi, bukan temporal split, dan "
        "dataset MovieLens 100K berasal dari periode 1997–1998 sehingga tidak langsung merepresentasikan kinerja "
        "produksi untuk pengguna baru atau interaksi masa depan; (4) kandidat terbaik Item-KNN (N = 100) berada "
        "pada batas atas grid uji; dan (5) matriks padat EASE berukuran O(M²) dengan inversi O(M³) memerlukan "
        "pendekatan aproksimasi untuk katalog berskala ratusan ribu item."
    )

    # BAB VI
    doc.add_page_break()
    _add_heading(doc, "BAB VI PENUTUP", level=1)
    _add_heading(doc, "6.1 Kesimpulan", level=2)
    for c in [
        "Sistem rekomendasi film LAYAR berhasil mengimplementasikan metode model-based collaborative filtering non-matrix factorization EASE (Steck, 2019) secara penuh pada 99.684 interaksi bersih MovieLens 100K (943 pengguna, 1.663 film kanonik).",
        "Pada evaluasi 5-fold luar yang identik di K = 5, 10, dan 20, EASE secara konsisten memperoleh nilai Precision, Recall, nDCG, dan Hit Rate lebih tinggi daripada Item-KNN kosinus dan MostPopular. Pada K = 10, EASE Tuned mencapai nDCG@10 = 0,3722 dan Hit Rate@10 = 0,8710, diikuti EASE Tetap (0,3644), Item-KNN Tuned (0,3368), Item-KNN Tetap (0,3230), dan MostPopular (0,1759).",
        "Validasi anti-kebocoran terverifikasi melalui uji mutasi rating uji luar yang tidak mengubah pemilihan parameter internal. Seleksi model demonstrasi akhir melalui 5-fold CV (seed = 142) menghasilkan artefak terisolasi λ = 200 tanpa mengubah konfigurasi bawaan baseline historis λ = 100.",
        "Aplikasi web LAYAR menyajikan empat tampilan penuh, penjelasan kontribusi bertanda per film secara eksak, fallback MostPopular untuk pengguna tanpa rating positif (ID 685), dan pelaporan parameter λ aktif secara jujur dari /health.",
    ]:
        doc.add_paragraph(c, style="List Number")

    _add_heading(doc, "6.2 Saran", level=2)
    doc.add_paragraph(
        "Pengembangan selanjutnya disarankan untuk: (1) menguji generalisasi kronologis menggunakan temporal split "
        "berbasis timestamp; (2) menambahkan uji signifikansi statistik berpasangan yang tepat untuk validasi silang; "
        "(3) memperluas grid ketetanggaan Item-KNN di atas N = 100; dan (4) menambahkan mekanisme input rating "
        "pengguna baru secara interaktif."
    )

    # DAFTAR PUSTAKA (Clickable links in DOCX & PDF)
    doc.add_page_break()
    _add_heading(doc, "DAFTAR PUSTAKA", level=1)
    for citation_prefix, url in references:
        rp = doc.add_paragraph()
        rp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        rp.paragraph_format.left_indent = Cm(1.0)
        rp.paragraph_format.first_line_indent = Cm(-1.0)
        rp.paragraph_format.space_after = Pt(5)
        r = rp.add_run(citation_prefix)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)
        _add_hyperlink(rp, url, url)

    # LAMPIRAN
    doc.add_page_break()
    _add_heading(doc, "LAMPIRAN", level=1)
    _add_heading(doc, "Lampiran A — Tautan Kode Sumber dan Perintah Reproduksi", level=2)
    p_src = doc.add_paragraph()
    p_src.add_run("Repositori kode sumber: ")
    _add_hyperlink(p_src, "https://github.com/hardiext/LAYAR_EASE", "https://github.com/hardiext/LAYAR_EASE")
    doc.add_paragraph(
        "Catatan status publikasi: revisi akhir Fase 04B saat ini berada pada cabang lokal cholid/layar-review "
        "dan belum dipublikasikan ke cabang main pada repositori jarak jauh. Tautan cabang atau commit final "
        "yang dapat diakses penguji akan diperbarui sebelum pengumpulan resmi ke LMS."
    )
    _add_code_block(
        doc,
        "Perintah instalasi dan reproduksi lokal (PowerShell dari root repositori)",
        "uv sync --frozen\n"
        "uv run --frozen python -c \"from pathlib import Path; from ml.data import download_movielens_100k; download_movielens_100k(Path('data/raw/ml-100k'))\"\n"
        "uv run --frozen python -m ml.train\n"
        "uv run --frozen python -m ml.select_final_model\n"
        "uv run --frozen pytest -q\n"
        "corepack pnpm --dir apps/web install --frozen-lockfile\n"
        "corepack pnpm --dir apps/web run build",
    )

    _add_heading(doc, "Lampiran B — Contoh Perhitungan Manual Lengkap 5×5 (Ilustrasi Sintetis)", level=2)
    doc.add_paragraph(
        "Contoh berikut merupakan ilustrasi sintetis 5 pengguna (U1–U5) × 5 film (M1–M5) yang terpisah "
        "sepenuhnya dari data MovieLens 100K, diverifikasi ulang dengan Python (float64) untuk menunjukkan "
        "seluruh tahap aljabar linear EASE (λ = 2,0) dan Item-KNN (N = 2)."
    )
    hdr_m = ["", "M1", "M2", "M3", "M4", "M5"]
    _add_table(doc, hdr_m, _matrix_rows_int(m_ease["R"], "U"), caption="Tabel L.1 Matriks rating awal R (5×5; 0 = belum dinilai; U1 memberi rating 2 pada M3).")
    _add_table(doc, hdr_m, _matrix_rows_int(m_ease["X"], "U"), caption="Tabel L.2 Matriks interaksi biner positif X (rating ≥ 4 → 1, lainnya → 0).")
    _add_table(doc, hdr_m, _matrix_rows_int(m_ease["Seen"], "U"), caption="Tabel L.3 Matriks penyaringan Seen (seluruh rating 1–5 → 1, termasuk M3 milik U1).")
    _add_table(doc, hdr_m, _matrix_rows_int(m_ease["G"], "M"), caption="Tabel L.4 Matriks Gram G = XᵀX (5×5).")
    _add_table(doc, hdr_m, _matrix_rows_float(m_ease["G_plus_lambda_I"], "M", 1), caption="Tabel L.5 Matriks terregularisasi G + λI (λ = 2,0).")
    _add_table(doc, hdr_m, _matrix_rows_float(m_ease["P"], "M", 4), caption="Tabel L.6 Matriks presisi P = (G + 2I)⁻¹ (5×5).")
    _add_table(doc, hdr_m, _matrix_rows_float(m_ease["B"], "M", 4), caption="Tabel L.7 Matriks bobot EASE B dengan B_ij = −P_ij / P_jj dan diag(B) = 0.")

    doc.add_paragraph(
        "Perkalian baris aktif U1 (X[U1] = [1, 1, 0, 0, 0]) dengan B menjumlahkan baris M1 dan M2 dari B:\n"
        "• s(U1, M1) = 0,0000 + 0,3053 = 0,3053 (disaring karena Seen[U1, M1] = 1)\n"
        "• s(U1, M2) = 0,2788 + 0,0000 = 0,2788 (disaring karena Seen[U1, M2] = 1)\n"
        "• s(U1, M3) = 0,1261 + 0,0360 = 0,1622 (disaring karena Seen[U1, M3] = 1, meski rating = 2)\n"
        "• s(U1, M4) = −0,0345 + 0,4741 = 0,4397 (kandidat layak → Peringkat #1)\n"
        "• s(U1, M5) = 0,1261 + 0,0360 = 0,1622 (kandidat layak → Peringkat #2)"
    )

    doc.add_paragraph(
        "Item-KNN kosinus (N = 2) pada matriks biner X yang sama: norma kolom ||x_j|| = √G_jj adalah "
        "[1,7321; 2,0000; 1,4142; 1,7321; 1,4142]. Sebagai contoh eksplisit, kemiripan kosinus antara M2 dan M4 "
        "adalah S(M2, M4) = G(M2, M4) / (||x_2|| · ||x_4||) = 3 / (2,0000 × 1,7321) = 0,8660. Untuk tiap kolom "
        "target j, aturan top-2 mempertahankan dua tetangga positif terbesar (seri diputus ID terkecil): pada "
        "kolom M4, tetangga terpilih adalah M2 (0,8660) dan M3 (0,4082); pada kolom M5, tetangga terpilih adalah "
        "M3 (0,5000) dan M1 (0,4082, menang pemutus seri atas M4 yang juga 0,4082)."
    )
    _add_table(doc, hdr_m, _matrix_rows_float(m_knn["S"], "M", 4), caption="Tabel L.8 Matriks kemiripan kosinus S (diagonal = 0).")
    _add_table(doc, hdr_m, _matrix_rows_float(m_knn["W_top2"], "M", 4), caption="Tabel L.9 Matriks bobot terpotong W_top2 (N = 2 tetangga per kolom target).")
    doc.add_paragraph(
        "Skor Item-KNN untuk U1 (X[U1] · W_top2) menghasilkan M4 = 0 + 0,8660 = 0,8660 (Peringkat #1) dan "
        "M5 = 0,4082 + 0 = 0,4082 (Peringkat #2), setelah M1, M2, dan M3 disaring oleh matriks Seen."
    )

    _add_heading(doc, "Lampiran C — Contoh Evaluasi Nyata Fold 1 Pengguna #1 (MovieLens 100K)", level=2)
    doc.add_paragraph(
        f"Terpisah dari ilustrasi sintetis di atas, Tabel L.10 menyajikan perhitungan aktual pada data MovieLens 100K "
        f"(Fold luar 1, Pengguna #1, EASE baseline λ = 100): jumlah positif latih = {ex_real['train_positives']}, "
        f"jumlah positif uji = {ex_real['test_positives_count']}, dan ditemukan {ex_real['hits']} judul relevan "
        f"pada posisi {ex_real['relevant_positions']}. Hasilnya: Precision@10 = {_fmt(ex_real['precision_at_10'])}, "
        f"Recall@10 = {_fmt(ex_real['recall_at_10'])}, DCG@10 = {_fmt(ex_real['dcg_at_10'])}, "
        f"IDCG@10 = {_fmt(ex_real['idcg_at_10'])}, nDCG@10 = {_fmt(ex_real['ndcg_at_10'])}, dan "
        f"Hit Rate@10 = {_fmt(ex_real['hit_rate_at_10'])}."
    )
    _add_table(
        doc,
        ["Peringkat", "ID Film", "Judul Film (Tahun)", "Skor EASE", "Relevan Uji", "Suku DCG"],
        [
            [
                f"#{t['rank']}",
                str(t["movie_id"]),
                f"{t['title']} ({t['year']})",
                _fmt(t["score"]),
                str(t["relevant"]),
                _fmt(t["dcg_term"]),
            ]
            for t in ex_real["top10"]
        ],
        caption="Tabel L.10 Rincian Top-10 aktual Pengguna #1 pada Fold luar 1 (MovieLens 100K, baseline λ = 100).",
    )

    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    docx_out = ROOT / "docs" / "phase05b" / "evidence" / "Laporan_LAYAR_EASE_05B.docx"
    doc.save(docx_out)
    print(f"Saved {docx_out}")

    # --- BUILD MATCHING HTML FOR PDF ---
    css = """
    @page { size: A4; margin: 2.3cm 2.2cm 2.3cm 2.6cm; }
    body { font-family: "Times New Roman", Georgia, serif; font-size: 11.5pt; line-height: 1.48; color: #111827; margin: 0; }
    p { text-align: justify; margin: 0 0 8px 0; }
    h1 { font-size: 14pt; color: #111827; border-bottom: 1px solid #D4D4D8; padding-bottom: 4px; margin: 18px 0 10px 0; page-break-after: avoid; }
    h2 { font-size: 12pt; color: #18181B; margin: 13px 0 6px 0; page-break-after: avoid; }
    .cover { text-align: center; padding-top: 36px; page-break-after: always; }
    .cover p { text-align: center; }
    .cover-draft { font-weight: bold; font-size: 12.5pt; letter-spacing: 0.04em; margin-bottom: 28px; }
    .cover-title { font-weight: bold; font-size: 16.5pt; line-height: 1.35; margin: 20px 0 10px 0; }
    .cover-app { font-style: italic; font-size: 12pt; margin-bottom: 28px; }
    .cover-inst { font-weight: bold; font-size: 12pt; margin-top: 80px; line-height: 1.6; }
    .page-break { page-break-before: always; }
    .tbl-caption { font-weight: bold; font-size: 10pt; margin: 10px 0 4px 0; page-break-after: avoid; }
    table { width: 100%; border-collapse: collapse; margin-bottom: 10px; font-size: 9.2pt; page-break-inside: avoid; }
    th { background: #18181B; color: #FFFFFF; padding: 5px 6px; text-align: left; border: 1px solid #3F3F46; }
    td { padding: 4px 6px; border: 1px solid #D4D4D8; vertical-align: top; }
    tbody tr:nth-child(even) { background: #F4F4F5; }
    figure { text-align: center; margin: 10px 0 12px 0; page-break-inside: avoid; }
    figure img { border: 1px solid #E4E4E7; border-radius: 4px; }
    figcaption { font-style: italic; font-size: 9.5pt; color: #3F3F46; margin-top: 4px; text-align: center; }
    .eq { display: flex; justify-content: space-between; align-items: center; margin: 8px 18px; font-family: "Cambria Math", "Times New Roman", serif; font-size: 11pt; page-break-inside: avoid; }
    .eq-body { flex: 1; text-align: center; }
    .eq-num { font-size: 10.5pt; color: #3F3F46; }
    .code-title { font-weight: bold; font-size: 9.8pt; margin: 8px 0 3px 0; page-break-after: avoid; }
    .code-box { background: #F4F4F5; border: 1px solid #D4D4D8; border-radius: 4px; padding: 8px 10px; font-family: Consolas, monospace; font-size: 8.5pt; line-height: 1.35; white-space: pre-wrap; margin: 0 0 10px 0; page-break-inside: avoid; }
    .ref-item { padding-left: 28px; text-indent: -28px; text-align: left; margin-bottom: 6px; font-size: 10.8pt; }
    a { color: #1D4ED8; text-decoration: underline; word-break: break-all; }
    ul, ol { margin: 4px 0 10px 20px; padding: 0; }
    li { margin-bottom: 4px; text-align: justify; }
    """

    refs_html = "".join(
        f'<p class="ref-item">{html.escape(prefix)}<a href="{html.escape(url)}">{html.escape(url)}</a></p>'
        for prefix, url in references
    )
    real_rows_html = [
        [f"#{t['rank']}", str(t["movie_id"]), f"{t['title']} ({t['year']})", _fmt(t["score"]), str(t["relevant"]), _fmt(t["dcg_term"])]
        for t in ex_real["top10"]
    ]

    body_html = f"""
    <div class="cover">
      <div class="cover-draft">DRAF LAPORAN TUGAS KELOMPOK CLO 2<br/>SISTEM PEMBERI REKOMENDASI</div>
      <div class="cover-title">Sistem Rekomendasi Film Menggunakan Model-Based Collaborative Filtering EASE pada Dataset MovieLens 100K</div>
      <div class="cover-app">Aplikasi: LAYAR (Layanan Rekomendasi Film Berbasis EASE)</div>
      <p><b>Disusun Oleh:</b></p>
      <table style="width:72%;margin:10px auto;">
        <thead><tr><th>Nama Anggota</th><th>NIM</th></tr></thead>
        <tbody><tr><td>&nbsp;</td><td>&nbsp;</td></tr><tr><td>&nbsp;</td><td>&nbsp;</td></tr><tr><td>&nbsp;</td><td>&nbsp;</td></tr></tbody>
      </table>
      <p style="font-style:italic;font-size:10.5pt;margin-top:10px;">Nomor Kelompok: &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</p>
      <div class="cover-inst">PROGRAM STUDI S1 INFORMATIKA<br/>FAKULTAS INFORMATIKA<br/>TELKOM UNIVERSITY PURWOKERTO<br/>2026</div>
    </div>

    <h1>RINGKASAN</h1>
    <p>Laporan ini menyajikan perancangan, implementasi, dan evaluasi sistem rekomendasi film LAYAR menggunakan metode model-based collaborative filtering non-matrix factorization, yaitu Embarrassingly Shallow Autoencoders (EASE, Steck 2019), pada dataset MovieLens 100K. Pembersihan deterministik atas 100.000 rating mentah menghasilkan 99.684 interaksi bersih yang mencakup 943 pengguna dan 1.663 film kanonik, dengan 55.198 interaksi positif pada ambang rating ≥ 4 (kepadatan 3,52%). Seluruh film yang pernah dinilai pengguna (rating 1–5) dicatat dalam matriks Seen untuk menyaring judul yang telah ditonton tanpa menghapus sinyal negatif.</p>
    <p>Laporan ini memisahkan secara eksplisit tiga konteks pemodelan agar interpretasi tetap akurat: (1) baseline historis tetap λ = 100 pada validasi silang 5-fold (nDCG@10 = 0,3644; Hit Rate@10 = 0,8627; Precision@10 = 0,2572; Recall@10 = 0,2840), yang menjadi konfigurasi bawaan API lokal; (2) evaluasi Nested Cross-Validation 5×3 dengan kandidat λ ∈ {{10, 50, 100, 200, 500, 1000}}, di mana validasi internal memilih λ = 500 pada kelima fold luar dan menghasilkan rata-rata uji luar nDCG@10 = 0,3722 dan Hit Rate@10 = 0,8710, mengungguli Item-KNN Tuned (nDCG@10 = 0,3368) dan MostPopular (nDCG@10 = 0,1759); serta (3) seleksi model demonstrasi akhir melalui 5-fold CV pada seluruh data pengembangan (seed = 142) yang memilih λ = 200 dengan skor seleksi internal nDCG@10 = 0,3733 (unggul tipis sekitar 0,0019 di atas λ = 500 sebesar 0,3714). Karena ukuran data latih, komposisi fold, dan seed berubah bersamaan antara kedua protokol, perbedaan kandidat terpilih tidak disimpulkan secara kausal, dan skor seleksi 0,3733 tidak diperlakukan sebagai skor uji independen model 100% data.</p>
    <p>Aplikasi web LAYAR (FastAPI + Next.js App Router) menyediakan antarmuka empat tampilan (Temukan, Riwayat, Profil Selera, Evaluasi), penjelasan kontribusi bertanda per film secara eksak, fallback MostPopular untuk pengguna tanpa rating positif (ID 685), pelaporan parameter λ aktif secara jujur dari endpoint /health, serta mode lokal offline bawaan dengan integrasi opsional Supabase dan TMDB.</p>

    <h1>DAFTAR ISI</h1>
    <ul>{"".join(f"<li>{html.escape(t)}</li>" for t in toc_lines)}</ul>

    <div class="page-break"></div>
    <h1>BAB I PENDAHULUAN</h1>
    <h2>1.1 Latar Belakang</h2>
    <p>Pertumbuhan katalog film digital menuntut sistem rekomendasi yang mampu menyaring ribuan judul menjadi daftar Top-N yang relevan bagi setiap pengguna. Pendekatan collaborative filtering memanfaatkan pola interaksi bersama antar pengguna tanpa bergantung pada metadata konten. Pada tugas kelompok CLO 2 mata kuliah Sistem Pemberi Rekomendasi, diperlukan metode model-based collaborative filtering di luar keluarga matrix factorization (MF) yang disertai evaluasi lintas fold yang sahih serta antarmuka pengguna untuk memasukkan ID pengguna aktif dan meninjau hasil rekomendasi.</p>
    <p>Metode Embarrassingly Shallow Autoencoders (EASE) yang diperkenalkan oleh Steck (2019) memenuhi persyaratan tersebut secara langsung. EASE mempelajari matriks bobot linear antarfilm melalui optimisasi kuadrat terkecil terregularisasi L2 dengan kendala diagonal nol dalam bentuk tertutup, tanpa ruang faktor laten maupun iterasi gradien. Proyek LAYAR mengimplementasikan EASE secara penuh pada dataset MovieLens 100K, membandingkannya terhadap baseline non-personalisasi MostPopular serta baseline memory-based terpersonalisasi Item-KNN kosinus, dan melengkapinya dengan Nested Cross-Validation serta analisis sensitivitas ambang rating.</p>
    <h2>1.2 Rumusan Masalah</h2>
    <ol>
      <li>Bagaimana merancang dan mengimplementasikan pipeline pembersihan data, matriks interaksi biner X, matriks penyaringan Seen, serta pelatihan model EASE secara deterministik pada dataset MovieLens 100K?</li>
      <li>Bagaimana kinerja EASE dibanding baseline non-personalisasi MostPopular dan baseline memory-based Item-KNN pada panjang daftar rekomendasi K = 5, 10, dan 20?</li>
      <li>Bagaimana pengaruh parameter regularisasi λ pada EASE dan ukuran ketetanggaan N pada Item-KNN melalui protokol Nested Cross-Validation 5×3 tanpa kebocoran data uji?</li>
      <li>Bagaimana perubahan ambang rating positif (≥ 3, ≥ 4, ≥ 5) memengaruhi metrik peringkat serta cakupan populasi pengguna yang layak dievaluasi?</li>
      <li>Bagaimana menyajikan rekomendasi, penjelasan kontribusi bertanda, fallback pengguna tanpa rating positif, dan pelaporan konfigurasi model aktif secara jujur dalam aplikasi web?</li>
    </ol>
    <h2>1.3 Tujuan dan Manfaat</h2>
    <p>Tujuan penelitian ini adalah membangun sistem rekomendasi film LAYAR berbasis EASE yang terverifikasi secara matematis, bebas kebocoran data, dan mudah didemonstrasikan secara lokal. Secara akademik, proyek ini mendokumentasikan perbandingan objektif antara metode model-based (EASE), memory-based (Item-KNN), dan non-personalisasi (MostPopular) beserta prosedur seleksi model akhir yang transparan.</p>
    <h2>1.4 Batasan Masalah</h2>
    <p>Eksperimen terbatas pada dataset MovieLens 100K historis (1997–1998) dengan 943 pengguna dan 1.663 film kanonik. Evaluasi bersifat offline menggunakan partisi 5-fold acak terstratifikasi per pengguna, bukan partisi kronologis (temporal split) maupun uji daring (online A/B testing). Metadata eksternal TMDB hanya bersifat opsional untuk tampilan visual dan tidak pernah digunakan dalam perhitungan skor.</p>

    <div class="page-break"></div>
    <h1>BAB II LANDASAN TEORI</h1>
    <h2>2.1 Sistem Rekomendasi dan Collaborative Filtering</h2>
    <p>Sistem rekomendasi memprediksi minat pengguna terhadap item yang belum pernah diakses berdasarkan jejak interaksi historis. Collaborative filtering dibagi menjadi dua paradigma utama: memory-based yang menghitung kemiripan langsung antar pengguna atau antar item dari matriks interaksi (Sarwar et al., 2001), dan model-based yang mengoptimalkan parameter model global dari data latih untuk menghasilkan skor inferensi.</p>
    <h2>2.2 Embarrassingly Shallow Autoencoders (EASE)</h2>
    <p>EASE (Steck, 2019) adalah model autoencoder linear dangkal tanpa faktor laten yang meminimalkan galat rekonstruksi kuadrat terkecil dengan penalti regularisasi L2 (Hoerl & Kennard, 1970) dan kendala diagonal nol:</p>
    {_html_eq("min<sub>B</sub> ||X &minus; X B||<sub>F</sub><sup>2</sup> + &lambda; ||B||<sub>F</sub><sup>2</sup> &nbsp;&nbsp; dengan syarat &nbsp;&nbsp; diag(B) = 0", "2.1")}
    <p>Kendala diag(B) = 0 mencegah solusi trivial B = I di mana setiap film sekadar menyalin dirinya sendiri. Dengan pengali Lagrange, diperoleh solusi bentuk tertutup eksak menggunakan matriks Gram G = X<sup>T</sup>X:</p>
    {_html_eq("P = (X<sup>T</sup>X + &lambda;I)<sup>&minus;1</sup>", "2.2")}
    {_html_eq("B<sub>ij</sub> = &minus;P<sub>ij</sub> / P<sub>jj</sub> &nbsp;(i &ne; j), &nbsp;&nbsp; B<sub>jj</sub> = 0", "2.3")}
    <p>Dalam implementasi numerik, P diperoleh dengan menyelesaikan sistem persamaan linear (G + &lambda;I) P = I menggunakan np.linalg.solve dalam presisi float64. Skor peringkat untuk pengguna u dihitung melalui perkalian linear s<sub>u</sub> = X[u] &middot; B. Karena tidak memakai aktivasi sigmoid atau softmax, skor EASE hanya merepresentasikan urutan preferensi relatif, bukan probabilitas.</p>
    <h2>2.3 Pembanding MostPopular dan Item-KNN Kosinus</h2>
    <p>MostPopular mengurutkan kandidat film berdasarkan jumlah pengguna unik yang memberikan rating positif (&ge; 4) pada data latih. Item-KNN berbasis kosinus (Sarwar et al., 2001) menghitung kemiripan berpasangan dari matriks ko-okurensi C = X<sup>T</sup>X:</p>
    {_html_eq("S<sub>ij</sub> = C<sub>ij</sub> / &radic;(C<sub>ii</sub> &middot; C<sub>jj</sub>) &nbsp;(penyebut &gt; 0, selain itu 0), &nbsp;&nbsp; S<sub>ii</sub> = 0", "2.4")}
    <p>Untuk setiap film target j, hanya N tetangga dengan kemiripan positif terbesar yang dipertahankan pada kolom W[:, j], dengan pemutusan seri deterministik berdasarkan ID film kanonik menaik. Skor kandidat pengguna u adalah s<sub>u</sub> = X[u] &middot; W.</p>
    <h2>2.4 Validasi Silang dan Nested Cross-Validation</h2>
    <p>Evaluasi pemilihan hiperparameter secara langsung pada fold uji yang sama menimbulkan bias seleksi optimistis (Varma &amp; Simon, 2006; Cawley &amp; Talbot, 2010). Oleh karena itu, proyek ini menerapkan Nested Cross-Validation 5&times;3: lima fold luar dipakai eksklusif untuk mengukur kinerja akhir, sedangkan tiga fold internal di dalam setiap data latih luar dipakai untuk memilih kandidat &lambda; atau N terbaik berdasarkan rata-rata nDCG@10.</p>
    <h2>2.5 Metrik Evaluasi Peringkat Top-N</h2>
    <p>Untuk setiap pengguna layak u dengan himpunan item uji relevan R<sub>u</sub> (|R<sub>u</sub>| &gt; 0) dan daftar Top-K dengan relevansi biner rel<sub>i</sub> &isin; {{0, 1}}:</p>
    {_html_eq("Precision@K = (1 / K) &middot; &Sigma;<sub>i=1..K</sub> rel<sub>i</sub>", "2.5")}
    {_html_eq("Recall@K = (1 / |R<sub>u</sub>|) &middot; &Sigma;<sub>i=1..K</sub> rel<sub>i</sub>", "2.6")}
    {_html_eq("Hit Rate@K = 1 jika &Sigma;<sub>i=1..K</sub> rel<sub>i</sub> &gt; 0, selain itu 0", "2.7")}
    {_html_eq("DCG@K = &Sigma;<sub>i=1..K</sub> rel<sub>i</sub> / log<sub>2</sub>(i + 1), &nbsp;&nbsp; IDCG@K = &Sigma;<sub>i=1..min(K, |R<sub>u</sub>|)</sub> 1 / log<sub>2</sub>(i + 1)", "2.8")}
    {_html_eq("nDCG@K = DCG@K / IDCG@K", "2.9")}
    <p>Rata-rata metrik dihitung secara aritmetika pada seluruh pengguna layak di tiap fold, lalu diagregasikan tanpa bobot lintas 5 fold beserta simpangan baku sampel (ddof = 1) (J&auml;rvelin &amp; Kek&auml;l&auml;inen, 2002).</p>

    <div class="page-break"></div>
    <h1>BAB III METODOLOGI DAN PERANCANGAN</h1>
    <h2>3.1 Sumber Dataset dan Pembersihan Deterministik</h2>
    <p>Dataset MovieLens 100K (GroupLens, 1998; Harper &amp; Konstan, 2015) terdiri atas 100.000 rating bintang 1–5 dari 943 pengguna terhadap 1.682 entri judul mentah. Pembersihan pada ml/data.py menghapus 9 rating pada judul 'unknown' (ID 267), lalu menggabungkan 18 kelompok duplikat (judul, tahun) eksak ke ID terkecil sebagai ID kanonik. Jika satu pengguna menilai film kanonik lebih dari sekali, sistem mempertahankan timestamp terbaru (seri diputus dengan ID asli terkecil), menghapus 307 rating ganda hingga diperoleh 99.684 interaksi bersih dan 1.663 film kanonik.</p>
    {_html_fig(FINAL_DIR / "diagrams" / "02_preprocessing_workflow.png", "Gambar 3.1 Alur pembersihan deterministik dataset MovieLens 100K.", max_w="90%", max_h="230px")}
    <h2>3.2 Pembentukan Matriks X, Matriks Seen, dan Arsitektur Sistem</h2>
    <p>Interaksi bersih dipetakan menjadi matriks biner X (943 &times; 1.663, float64) yang bernilai 1,0 untuk rating 4–5 (55.198 interaksi positif, kepadatan 3,52%) dan 0,0 untuk lainnya. Secara terpisah, matriks boolean Seen (943 &times; 1.663) menandai seluruh 99.684 rating (1–5) agar film yang sudah dinilai tidak direkomendasikan kembali. Arsitektur sistem terdiri atas lapisan ML offline (ml/), REST API FastAPI (apps/api/), dan antarmuka Next.js App Router (apps/web/) yang berkomunikasi melalui kontrak JSON tervalidasi.</p>
    {_html_fig(FINAL_DIR / "diagrams" / "01_system_architecture.png", "Gambar 3.2 Arsitektur sistem LAYAR (pipeline ML offline, API FastAPI, antarmuka web, dan integrasi opsional).", max_w="92%", max_h="250px")}
    <h2>3.3 Rancangan Evaluasi, Anti-Kebocoran, dan Tiga Konteks Model</h2>
    <p>Pembagian 5 fold luar menggunakan seed = 42 dengan stratifikasi per pengguna terpisah antara rating 4–5 dan rating 1–3, menghasilkan sidik jari SHA-256 keanggotaan fold tetap b88eb63307f1bf7f9b18994b874821b36b1788103d5c9b8c5685207b5fd6359b. Seluruh matriks X, Seen, bobot EASE, kemiripan Item-KNN, dan popularitas dibangun ulang murni dari data latih tiap fold tanpa negative sampling.</p>
    {_html_fig(FINAL_DIR / "diagrams" / "05_nested_cv_workflow.png", "Gambar 3.3 Protokol Nested Cross-Validation 5×3 dan isolasi data uji luar.", max_w="92%", max_h="240px")}
    <p>Tiga konteks model dipisahkan secara tegas: (1) Baseline historis tetap &lambda; = 100 (5-fold CV acuan dan default artefak ml/artifacts/); (2) Nested CV 5&times;3 Fase 03 (memilih &lambda; = 500 pada 5/5 fold luar untuk mengukur prosedur tuning); serta (3) Seleksi model akhir Fase 04 melalui 5-fold CV internal pada 100% data pengembangan (seed = 142) yang memilih &lambda; = 200 untuk artefak demonstrasi terisolasi ml/artifacts/final/.</p>

    <div class="page-break"></div>
    <h1>BAB IV IMPLEMENTASI SISTEM</h1>
    <h2>4.1 Alur Eksekusi End-to-End dari Input ID hingga UI</h2>
    <ol>
      <li><b>Input pengguna &amp; penjaga balapan permintaan</b> (<code>apps/web/src/components/LayarApp.tsx</code>): saat pengguna memasukkan ID (1–943) dan memilih limit (5, 10, atau 20), <code>fetchRecommendations</code> membatalkan permintaan lama melalui <code>AbortController</code> serta mencocokkan penghitung <code>recRequestSeqRef</code> agar respons lambat tidak menimpa hasil terbaru.</li>
      <li><b>Validasi rute &amp; kontrak HTTP</b> (<code>apps/api/main.py</code>): endpoint <code>GET /api/v1/users/{{user_id}}/recommendations</code> memvalidasi batas <code>limit</code> (1–50) dan mengembalikan HTTP 404 untuk ID tak terdaftar (misalnya ID 9999). Endpoint <code>/health</code> mengekspos <code>lambda_reg</code>, <code>data_mode</code>, dan <code>model_version</code> aktif.</li>
      <li><b>Pemuatan artefak terverifikasi</b> (<code>apps/api/store.py</code> &amp; <code>ml/artifacts.py</code>): saat startup, <code>LocalDataStore</code> memuat artefak <code>.npz</code> dan <code>manifest.json</code> dari <code>ml/artifacts/</code> (bawaan &lambda; = 100) atau direktori pada <code>LAYAR_ARTIFACTS_DIR</code> (misalnya <code>ml/artifacts/final</code> untuk &lambda; = 200) dengan validasi hash SHA-256, dimensi, dan diagonal nol tanpa <code>pickle</code>.</li>
      <li><b>Penyaringan kandidat, pemeringkatan, dan penjelasan</b> (<code>ml/model.py</code>): <code>recommend_for_user</code> memeriksa apakah jumlah rating positif pengguna &gt; 0. Jika ya, dihitung <code>scores = X[u] @ B</code>; jika 0 (ID 685), dipakai fallback <code>MostPopular</code>. <code>rank_candidates</code> menyaring <code>~seen[u]</code> dan mengurutkan skor menurun dengan pemutus seri <code>canonical_movie_id</code> menaik. Endpoint <code>GET /api/v1/users/{{user_id}}/explain/{{movie_id}}</code> memanggil <code>explain_recommendation</code>.</li>
      <li><b>Penyajian antarmuka &amp; transparansi parameter</b> (<code>LayarApp.tsx</code>, <code>ExplanationModal.tsx</code>, <code>EvaluationView.tsx</code>): label &lambda; aktif dibaca langsung dari <code>/health</code>. Saat memuat ditampilkan status netral; saat gagal ditampilkan &ldquo;Parameter model belum tersedia&rdquo; tanpa menebak &lambda; = 100; jika sumber metadata tidak sinkron ditampilkan peringatan eksplisit.</li>
    </ol>
    <h2>4.2 Cuplikan Kode Inti</h2>
    {_html_code("Cuplikan 4.1 Pelatihan bentuk tertutup EASE (ml/model.py::fit_ease)", code_fit_ease)}
    {_html_code("Cuplikan 4.2 Penyaringan Seen dan pemutus seri deterministik (ml/model.py::rank_candidates)", code_rank)}
    {_html_code("Cuplikan 4.3 Validasi ID pengguna dan penyajian rekomendasi (apps/api/main.py)", code_api_route)}
    <h2>4.3 Pemisahan Mode Lokal Bawaan dan Integrasi Opsional</h2>
    <p>Secara bawaan, LAYAR berjalan pada <code>LAYAR_DATA_MODE=local</code> yang sepenuhnya offline menggunakan artefak lokal tanpa ketergantungan jaringan eksternal. Integrasi basis data Supabase (<code>LAYAR_DATA_MODE=supabase</code> melalui <code>apps/api/supabase_store.py</code> dan skema 9 tabel <code>supabase/migrations/0001_init_layar.sql</code>) serta pengayaan poster TMDB (<code>ml/tmdb.py</code>) bersifat opsional. Apabila poster TMDB tidak tersedia, <code>PosterArtwork</code> menampilkan kartu tipografi monokrom bawaan tanpa mengganggu skor maupun urutan rekomendasi.</p>
    <h2>4.4 Bukti Antarmuka Aktual pada Model Akhir (&lambda; = 200)</h2>
    <p>Seluruh tangkapan layar berikut direkam langsung dari server lokal aktif dengan konfigurasi model demonstrasi akhir (<code>LAYAR_DATA_MODE=local</code>, <code>LAYAR_ARTIFACTS_DIR=ml/artifacts/final</code>, &lambda; = 200). Sebagai pembanding, pada baseline historis &lambda; = 100, Pengguna #1 juga menempatkan <i>Schindler's List</i> di peringkat #1 dengan skor 0,4767 (vs 0,5670 pada &lambda; = 200) dan Pengguna #42 menempatkan <i>The Rock</i> di peringkat #1 dengan skor 0,6285 (vs 0,6849 pada &lambda; = 200).</p>
    {_html_fig(ss_dir / "02-user-1-final-lambda200.png", "Gambar 4.1 Halaman Temukan Pengguna #1 pada model akhir EASE (λ = 200): Schindler's List (#1, skor 0,5670).", max_w="88%", max_h="290px")}
    {_html_fig(ss_dir / "04-penjelasan-user-42-final-lambda200.png", "Gambar 4.2 Dialog penjelasan 'Kenapa film ini?' Pengguna #42 → The Rock (λ = 200): skor 0,6849 = +0,9822 (68 positif) − 0,2973 (47 negatif).", max_w="88%", max_h="290px")}
    {_html_fig(ss_dir / "05-fallback-user-685.png", "Gambar 4.3 Penanganan pengguna tanpa rating positif (Pengguna #685, 20 film dinilai, 0 positif): fallback MostPopular (Star Wars, 501 penyuka).", max_w="88%", max_h="280px")}
    <p>Pengguna #685 membuktikan mekanisme fallback jujur: karena vektor biner X[685] bernilai nol seluruhnya, sistem menyajikan film terpopuler di katalog sambil tetap menyaring 20 judul yang sudah dinilai. Masukan ID tidak valid (9999) menghasilkan pesan galat HTTP 404 yang jelas dan langsung mengosongkan daftar rekomendasi lama.</p>
    {_html_fig(ss_dir / "07-evaluasi-baseline.png", "Gambar 4.4 Tab Evaluasi menampilkan ringkasan 5-fold baseline historis (λ = 100), pembanding Multi-K, dan status model aktif yang terpisah jelas.", max_w="88%", max_h="280px")}
    {_html_fig(ss_dir / "08-evaluasi-threshold.png", "Gambar 4.5 Sub-tab Sensitivitas Ambang Rating (≥ 3, ≥ 4, ≥ 5) beserta tabel pengaruh panjang riwayat (4.704 pasangan pengguna–fold).", max_w="88%", max_h="280px")}

    <div class="page-break"></div>
    <h1>BAB V HASIL DAN PEMBAHASAN</h1>
    <h2>5.1 Perbandingan Lima Konfigurasi pada K = 5, 10, dan 20</h2>
    <p>Seluruh 60 nilai agregat (5 konfigurasi &times; 3 panjang daftar &times; 4 metrik) beserta simpangan baku sampel (ddof = 1) telah direkonsiliasi ulang langsung dari 300 nilai per-fold pada <code>hasil/eksperimen/phase03/outer_metrics_per_fold.csv</code> dengan selisih 0,0.</p>
    {_html_table(tbl_comp_headers, tbl_comp_rows, "Tabel 5.1 Ringkasan evaluasi 5-fold luar (rata-rata ± SD sampel, ddof = 1) pada K = 5, 10, dan 20.")}
    <p>Hasil pada Tabel 5.1 memperlihatkan tiga pola utama. Pertama, personalisasi memberi lompatan besar dibanding baseline non-personalisasi: pada K = 10, Item-KNN Tetap (N = 40) meningkatkan nDCG@10 dari 0,1759 (MostPopular) menjadi 0,3230 (+83,61% relatif), sementara EASE Tetap (&lambda; = 100) mencapai 0,3644 (+107,13% relatif terhadap MostPopular dan +12,82% di atas Item-KNN Tetap). Kedua, penyetelan melalui Nested CV 5&times;3 meningkatkan kinerja uji luar kedua metode terpersonalisasi: EASE Tuned naik menjadi nDCG@10 = 0,3722 (+0,0078 absolut atau +2,15% relatif atas EASE Tetap) dan Item-KNN Tuned naik menjadi 0,3368 (+0,0138 absolut atau +4,27% relatif atas Item-KNN Tetap). EASE Tuned tetap mengungguli Item-KNN Tuned sebesar +0,0354 (+10,51% relatif) pada nDCG@10.</p>
    <p>Ketiga, perilaku lintas K = 5, 10, dan 20 mencerminkan trade-off fundamental daftar Top-N. Karena daftar Top-5 adalah awalan Top-10 dan Top-10 adalah awalan Top-20, Recall@K dan Hit Rate@K meningkat monoton pada seluruh model (pada EASE Tetap: Recall naik 0,1895 &rarr; 0,2840 &rarr; 0,3983; Hit Rate naik 0,7728 &rarr; 0,8627 &rarr; 0,9281). Sebaliknya, Precision@K turun (0,3210 &rarr; 0,2572 &rarr; 0,1935) karena penyebut K bertambah lebih cepat dibanding tambahan hit di posisi bawah. Pola non-monoton pada nDCG@K (0,3732 &rarr; 0,3644 &rarr; 0,3764) terjadi karena IDCG@K mencapai plafon min(K, |R<sub>u</sub>|) bagi pengguna dengan sedikit film relevan, sehingga hit tambahan di peringkat 11–20 menaikkan DCG tanpa menaikkan penyebut IDCG.</p>
    <p>Penting pula memisahkan metrik tingkat film dan tingkat pengguna: Precision@10 sebesar 25,72% berarti rata-rata ~2,57 dari 10 film yang direkomendasikan relevan, sedangkan Hit Rate@10 sebesar 86,27% berarti 86,27% pengguna memperoleh minimal satu film relevan di dalam daftar 10 besar. Hit Rate tidak boleh ditafsirkan sebagai akurasi klasifikasi keseluruhan.</p>
    {_html_fig(ROOT / "hasil" / "eksperimen" / "phase03" / "fixed_vs_tuned_comparison.png", "Gambar 5.1 Perbandingan lima konfigurasi (tetap vs tuned) pada K = 10 berdasarkan 5-fold uji luar.", max_w="88%", max_h="290px")}

    <h2>5.2 Analisis Regularisasi EASE, Tetangga Item-KNN, dan Seleksi Model Akhir</h2>
    <p>Pada validasi internal 3-fold di dalam Nested CV 5&times;3 (90 evaluasi internal per metode), kandidat EASE &lambda; = 500 memperoleh rata-rata nDCG@10 internal tertinggi (0,2817) dan terpilih konsisten pada 5 dari 5 fold luar. Untuk Item-KNN, N = 100 memperoleh rata-rata nDCG@10 internal tertinggi (0,2518) pada 5/5 fold luar. Kurva validasi saja tidak membuktikan overfitting pada &lambda; = 10 maupun underfitting pada &lambda; = 1000; kesimpulan yang sah adalah &lambda; = 500 merupakan kandidat terbaik di antara grid yang diuji pada protokol 5&times;3. Demikian pula, N = 100 berada tepat pada batas atas grid kandidat [10, 20, 40, 60, 80, 100], sehingga tidak boleh diklaim sebagai optimum global Item-KNN.</p>
    {_html_fig(ROOT / "hasil" / "eksperimen" / "phase03" / "ease_lambda_validation.png", "Gambar 5.2 Profil rata-rata nDCG@10 validasi internal EASE pada kandidat λ (Nested CV 5×3).", max_w="86%", max_h="265px")}
    {_html_fig(ROOT / "hasil" / "eksperimen" / "phase03" / "itemknn_neighbor_validation.png", "Gambar 5.3 Profil rata-rata nDCG@10 validasi internal Item-KNN (N = 100 merupakan batas atas grid uji).", max_w="86%", max_h="265px")}
    <p>Untuk memilih parameter model demonstrasi akhir pada 100% data pengembangan bersih tanpa menyentuh skor uji luar, dijalankan 5-fold CV internal terpisah (seed = 142, <code>ml/select_final_model.py</code>). Tabel 5.2 menunjukkan bahwa kandidat &lambda; = 200 mencapai rata-rata nDCG@10 = 0,3733 (tepatnya 0,37330986), unggul tipis sekitar {_fmt(diff_200_500, 4)} (+{_fmt(diff_200_500, 6)}) dibanding &lambda; = 500 (0,37138274). Karena ukuran data latih (~53% vs ~80%), komposisi fold, dan seed acak (42 + f vs 142) berubah bersamaan antara protokol 5&times;3 dan 5-fold penuh, kedua protokol ini tidak menetapkan penyebab kausal mengapa nilai terpilih bergeser dari 500 ke 200. Skor 0,3733 merupakan skor seleksi internal, bukan skor uji independen bagi model final yang dilatih pada seluruh 99.684 interaksi.</p>
    {_html_table(tbl_final_sel_headers, tbl_final_sel_rows, "Tabel 5.2 Hasil seleksi model akhir 5-fold CV pada seluruh data pengembangan (seed = 142).")}

    <h2>5.3 Sensitivitas Ambang Rating Positif dan Populasi Irisan Pengguna</h2>
    <p>Mengubah ambang rating positif (&ge; 3, &ge; 4, &ge; 5) mengubah definisi relevansi itu sendiri sekaligus mengubah jumlah pengguna yang memiliki minimal satu film relevan pada data uji. Pada ambang &ge; 3 (82.264 interaksi positif), rata-rata 942,6 pengguna/fold layak dievaluasi; pada &ge; 4 (55.198 positif), 940,8 pengguna/fold; sedangkan pada &ge; 5 (21.140 positif), sebanyak 133,2 pengguna/fold tersisih (total 666 pasangan pengguna–fold tersisih dan 39 fallback cold-start), menyisakan 809,8 pengguna/fold.</p>
    {_html_table(tbl_thresh_a_headers, tbl_thresh_a_rows, "Tabel 5.3 Analisis A — Sensitivitas ambang rating pada seluruh pengguna layak tiap ambang (K = 10).")}
    {_html_table(tbl_thresh_b_headers, tbl_thresh_b_rows, "Tabel 5.4 Analisis B — Sensitivitas ambang pada irisan pengguna yang sama (809,8 pengguna/fold, K = 10).")}
    <p>Membandingkan Analisis A dan B memisahkan efek pergeseran populasi dari perubahan definisi relevansi. Pada ambang &ge; 4, membatasi evaluasi pada 809,8 pengguna irisan menaikkan nDCG@10 EASE dari 0,3644 ke 0,3781 karena pengguna yang sering memberi bintang 5 cenderung memiliki riwayat lebih padat. Meskipun ambang &ge; 3 menghasilkan angka numerik tertinggi (0,4131), ambang tersebut tidak dipilih karena rating bintang 3 bersifat netral; ambang &ge; 4 dipertahankan sebagai definisi operasional preferensi positif.</p>

    <h2>5.4 Pengaruh Panjang Riwayat dan Waktu Komputasi</h2>
    <p>Tabel 5.5 mengelompokkan 4.704 pasangan pengguna–fold (bukan 4.704 pengguna unik, melainkan akumulasi 940,8 pengguna layak &times; 5 fold pada baseline &lambda; = 100) berdasarkan jumlah film positif pada data latih. Kelompok aktif (50+) mencapai Precision@10 = 44,76% dan Hit Rate@10 = 98,68%, namun Recall@10 turun ke 19,48% karena daftar berisi 10 judul secara matematis hanya dapat mencakup sebagian kecil dari puluhan film positif uji mereka. Dari sisi komputasi (AMD Ryzen 5 5600U, 16 GB RAM, maksimum 4 thread BLAS), keseluruhan pipeline Fase 03 selesai dalam {_fmt(runtime_p3['total_elapsed_seconds'], 2)} detik (~0,30 detik per fit EASE).</p>
    {_html_table(tbl_hb_headers, tbl_hb_rows, "Tabel 5.5 Pengaruh panjang riwayat positif latih pada 4.704 pasangan pengguna–fold (baseline λ = 100).")}

    <h2>5.5 Keterbatasan Penelitian</h2>
    <p>Penelitian ini memiliki beberapa keterbatasan yang perlu dicatat secara terbuka: (1) seluruh perbandingan antar model dilaporkan secara deskriptif (rata-rata &plusmn; SD sampel) tanpa klaim signifikansi statistik formal karena 5 fold validasi silang memiliki data latih yang saling tumpang tindih; (2) hasil 5 fold luar baseline historis telah diamati pada fase sebelumnya sehingga tidak dapat diklaim sebagai set uji eksternal yang sepenuhnya tak pernah dilihat; (3) partisi bersifat acak terstratifikasi, bukan temporal split, dan dataset MovieLens 100K berasal dari periode 1997–1998 sehingga tidak langsung merepresentasikan kinerja produksi untuk pengguna baru atau interaksi masa depan; (4) kandidat terbaik Item-KNN (N = 100) berada pada batas atas grid uji; dan (5) matriks padat EASE berukuran O(M<sup>2</sup>) dengan inversi O(M<sup>3</sup>) memerlukan pendekatan aproksimasi untuk katalog berskala ratusan ribu item.</p>

    <div class="page-break"></div>
    <h1>BAB VI PENUTUP</h1>
    <h2>6.1 Kesimpulan</h2>
    <ol>
      <li>Sistem rekomendasi film LAYAR berhasil mengimplementasikan metode model-based collaborative filtering non-matrix factorization EASE (Steck, 2019) secara penuh pada 99.684 interaksi bersih MovieLens 100K (943 pengguna, 1.663 film kanonik).</li>
      <li>Pada evaluasi 5-fold luar yang identik di K = 5, 10, dan 20, EASE secara konsisten memperoleh nilai Precision, Recall, nDCG, dan Hit Rate lebih tinggi daripada Item-KNN kosinus dan MostPopular. Pada K = 10, EASE Tuned mencapai nDCG@10 = 0,3722 dan Hit Rate@10 = 0,8710, diikuti EASE Tetap (0,3644), Item-KNN Tuned (0,3368), Item-KNN Tetap (0,3230), dan MostPopular (0,1759).</li>
      <li>Validasi anti-kebocoran terverifikasi melalui uji mutasi rating uji luar yang tidak mengubah pemilihan parameter internal. Seleksi model demonstrasi akhir melalui 5-fold CV (seed = 142) menghasilkan artefak terisolasi &lambda; = 200 tanpa mengubah konfigurasi bawaan baseline historis &lambda; = 100.</li>
      <li>Aplikasi web LAYAR menyajikan empat tampilan penuh, penjelasan kontribusi bertanda per film secara eksak, fallback MostPopular untuk pengguna tanpa rating positif (ID 685), dan pelaporan parameter &lambda; aktif secara jujur dari /health.</li>
    </ol>
    <h2>6.2 Saran</h2>
    <p>Pengembangan selanjutnya disarankan untuk: (1) menguji generalisasi kronologis menggunakan temporal split berbasis timestamp; (2) menambahkan uji signifikansi statistik berpasangan yang tepat untuk validasi silang; (3) memperluas grid ketetanggaan Item-KNN di atas N = 100; dan (4) menambahkan mekanisme input rating pengguna baru secara interaktif.</p>

    <div class="page-break"></div>
    <h1>DAFTAR PUSTAKA</h1>
    {refs_html}

    <div class="page-break"></div>
    <h1>LAMPIRAN</h1>
    <h2>Lampiran A — Tautan Kode Sumber dan Perintah Reproduksi</h2>
    <p>Repositori kode sumber: <a href="https://github.com/hardiext/LAYAR_EASE">https://github.com/hardiext/LAYAR_EASE</a></p>
    <p><i>Catatan status publikasi:</i> revisi akhir Fase 04B saat ini berada pada cabang lokal <code>cholid/layar-review</code> dan belum dipublikasikan ke cabang <code>main</code> pada repositori jarak jauh. Tautan cabang atau commit final yang dapat diakses penguji akan diperbarui sebelum pengumpulan resmi ke LMS.</p>
    {_html_code("Perintah instalasi dan reproduksi lokal (PowerShell dari root repositori)", "uv sync --frozen\nuv run --frozen python -c \"from pathlib import Path; from ml.data import download_movielens_100k; download_movielens_100k(Path('data/raw/ml-100k'))\"\nuv run --frozen python -m ml.train\nuv run --frozen python -m ml.select_final_model\nuv run --frozen pytest -q\ncorepack pnpm --dir apps/web install --frozen-lockfile\ncorepack pnpm --dir apps/web run build")}

    <h2>Lampiran B — Contoh Perhitungan Manual Lengkap 5&times;5 (Ilustrasi Sintetis)</h2>
    <p>Contoh berikut merupakan ilustrasi sintetis 5 pengguna (U1–U5) &times; 5 film (M1–M5) yang terpisah sepenuhnya dari data MovieLens 100K, diverifikasi ulang dengan Python (float64) untuk menunjukkan seluruh tahap aljabar linear EASE (&lambda; = 2,0) dan Item-KNN (N = 2).</p>
    {_html_table(hdr_m, _matrix_rows_int(m_ease["R"], "U"), "Tabel L.1 Matriks rating awal R (5×5; 0 = belum dinilai; U1 memberi rating 2 pada M3).")}
    {_html_table(hdr_m, _matrix_rows_int(m_ease["X"], "U"), "Tabel L.2 Matriks interaksi biner positif X (rating ≥ 4 → 1, lainnya → 0).")}
    {_html_table(hdr_m, _matrix_rows_int(m_ease["Seen"], "U"), "Tabel L.3 Matriks penyaringan Seen (seluruh rating 1–5 → 1, termasuk M3 milik U1).")}
    {_html_table(hdr_m, _matrix_rows_int(m_ease["G"], "M"), "Tabel L.4 Matriks Gram G = XᵀX (5×5).")}
    {_html_table(hdr_m, _matrix_rows_float(m_ease["G_plus_lambda_I"], "M", 1), "Tabel L.5 Matriks terregularisasi G + λI (λ = 2,0).")}
    {_html_table(hdr_m, _matrix_rows_float(m_ease["P"], "M", 4), "Tabel L.6 Matriks presisi P = (G + 2I)⁻¹ (5×5).")}
    {_html_table(hdr_m, _matrix_rows_float(m_ease["B"], "M", 4), "Tabel L.7 Matriks bobot EASE B dengan B_ij = −P_ij / P_jj dan diag(B) = 0.")}
    <p><b>Perkalian baris aktif U1</b> (X[U1] = [1, 1, 0, 0, 0]) dengan B menjumlahkan baris M1 dan M2 dari B: s(U1, M1) = 0,3053 (disaring Seen), s(U1, M2) = 0,2788 (disaring Seen), s(U1, M3) = 0,1622 (disaring Seen meskipun rating = 2), <b>s(U1, M4) = &minus;0,0345 + 0,4741 = 0,4397 (Peringkat #1)</b>, dan <b>s(U1, M5) = 0,1261 + 0,0360 = 0,1622 (Peringkat #2)</b>.</p>
    <p><b>Item-KNN kosinus (N = 2) pada matriks biner X yang sama:</b> norma kolom ||x<sub>j</sub>|| = &radic;G<sub>jj</sub> adalah [1,7321; 2,0000; 1,4142; 1,7321; 1,4142]. Contoh eksplisit: S(M2, M4) = 3 / (2,0000 &times; 1,7321) = 0,8660. Aturan top-2 per kolom target mempertahankan dua tetangga positif terbesar (seri diputus ID terkecil): pada M4 terpilih M2 (0,8660) dan M3 (0,4082); pada M5 terpilih M3 (0,5000) dan M1 (0,4082, menang pemutus seri atas M4).</p>
    {_html_table(hdr_m, _matrix_rows_float(m_knn["S"], "M", 4), "Tabel L.8 Matriks kemiripan kosinus S (diagonal = 0).")}
    {_html_table(hdr_m, _matrix_rows_float(m_knn["W_top2"], "M", 4), "Tabel L.9 Matriks bobot terpotong W_top2 (N = 2 tetangga per kolom target).")}
    <p>Skor Item-KNN untuk U1 (X[U1] &middot; W<sub>top2</sub>) menghasilkan <b>M4 = 0,8660 (Peringkat #1)</b> dan <b>M5 = 0,4082 (Peringkat #2)</b>, setelah M1, M2, dan M3 disaring oleh matriks Seen.</p>

    <h2>Lampiran C — Contoh Evaluasi Nyata Fold 1 Pengguna #1 (MovieLens 100K)</h2>
    <p>Terpisah dari ilustrasi sintetis di atas, Tabel L.10 menyajikan perhitungan aktual pada data MovieLens 100K (Fold luar 1, Pengguna #1, EASE baseline &lambda; = 100): positif latih = {ex_real['train_positives']}, positif uji = {ex_real['test_positives_count']}, hits = {ex_real['hits']} pada posisi {ex_real['relevant_positions']}. Hasilnya: Precision@10 = {_fmt(ex_real['precision_at_10'])}, Recall@10 = {_fmt(ex_real['recall_at_10'])}, DCG@10 = {_fmt(ex_real['dcg_at_10'])}, IDCG@10 = {_fmt(ex_real['idcg_at_10'])}, nDCG@10 = {_fmt(ex_real['ndcg_at_10'])}, dan Hit Rate@10 = {_fmt(ex_real['hit_rate_at_10'])}.</p>
    {_html_table(["Peringkat", "ID Film", "Judul Film (Tahun)", "Skor EASE", "Relevan Uji", "Suku DCG"], real_rows_html, "Tabel L.10 Rincian Top-10 aktual Pengguna #1 pada Fold luar 1 (MovieLens 100K, baseline λ = 100).")}
    """

    html_out = SCRATCH_DIR / "Laporan_LAYAR_EASE_05B.html"
    html_out.write_text(
        f'<!DOCTYPE html><html lang="id"><head><meta charset="utf-8"><style>{css}</style></head><body>{body_html}</body></html>',
        encoding="utf-8",
    )
    print(f"Saved {html_out}")


def build_qbank() -> None:
    md_path = RELEASE_DIR / "Tanya_Jawab_LAYAR_04B.md"
    raw_md = md_path.read_text(encoding="utf-8")
    # Strict verification: zero raw $ delimiters or LaTeX commands
    assert "$" not in raw_md, "Raw dollar delimiter found in Tanya_Jawab_LAYAR_04B.md!"
    assert "\\" not in raw_md, "Raw backslash LaTeX command found in Tanya_Jawab_LAYAR_04B.md!"

    q_count = len(re.findall(r"^### Q\d{2}\.", raw_md, flags=re.MULTILINE))
    assert q_count == 40, f"Expected 40 questions, found {q_count}"

    doc = Document()
    _configure_docx(doc)

    html_parts: list[str] = []
    for line in raw_md.splitlines():
        s = line.strip()
        if not s or s == "---":
            continue
        if s.startswith("# "):
            title = s[2:]
            _add_heading(doc, title, level=1)
            html_parts.append(f"<h1>{html.escape(title)}</h1>")
        elif s.startswith("## "):
            sub = s[3:]
            _add_heading(doc, sub, level=1)
            html_parts.append(f"<h2>{html.escape(sub)}</h2>")
        elif s.startswith("### "):
            q = s[4:]
            _add_heading(doc, q, level=2)
            html_parts.append(f"<h3>{html.escape(q)}</h3>")
        else:
            clean = re.sub(r"`([^`]+)`", r"\1", s)
            clean_docx = re.sub(r"\*\*([^*]+)\*\*", r"\1", clean)
            clean_docx = re.sub(r"\*([^*]+)\*", r"\1", clean_docx)
            p = doc.add_paragraph(clean_docx)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.35

            h_line = html.escape(s)
            h_line = re.sub(r"`([^`]+)`", r"<code>\1</code>", h_line)
            h_line = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", h_line)
            h_line = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", h_line)
            html_parts.append(f"<p>{h_line}</p>")

    docx_out = RELEASE_DIR / "Tanya_Jawab_LAYAR_04B.docx"
    doc.save(docx_out)
    print(f"Saved {docx_out} ({q_count} questions)")

    css = """
    @page { size: A4; margin: 2.2cm 2.1cm 2.2cm 2.4cm; }
    body { font-family: "Times New Roman", Georgia, serif; font-size: 11pt; line-height: 1.42; color: #111827; margin: 0; }
    h1 { font-size: 14.5pt; border-bottom: 1.5px solid #18181B; padding-bottom: 5px; margin: 0 0 12px 0; }
    h2 { font-size: 12.5pt; color: #18181B; background: #F4F4F5; padding: 5px 8px; border-left: 3px solid #18181B; margin: 16px 0 8px 0; page-break-after: avoid; }
    h3 { font-size: 11.2pt; color: #111827; margin: 11px 0 4px 0; page-break-after: avoid; }
    p { text-align: justify; margin: 0 0 4px 0; }
    code { font-family: Consolas, monospace; font-size: 9.5pt; background: #F4F4F5; padding: 0 3px; border-radius: 2px; }
    """
    html_out = SCRATCH_DIR / "Tanya_Jawab_LAYAR_04B.html"
    html_out.write_text(
        f'<!DOCTYPE html><html lang="id"><head><meta charset="utf-8"><style>{css}</style></head><body>{"".join(html_parts)}</body></html>',
        encoding="utf-8",
    )
    print(f"Saved {html_out}")


if __name__ == "__main__":
    build_report()
    pass

