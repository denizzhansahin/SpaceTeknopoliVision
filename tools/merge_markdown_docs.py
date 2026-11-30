#!/usr/bin/env python3
"""
SpaceTeknopoliVision - Master Markdown & PDF Birleştirici ve Üretici
Tüm .md dosyalarını güvenle birleştirir, döngüyü/şişmeyi önler ve doğrudan PDF çıktısı üretir.
"""

import os
import sys
import glob
import time
import html
import argparse

# ReportLab ve Font Tanımları
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Preformatted
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

FONT_REGULAR = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_ITALIC = "/System/Library/Fonts/Supplemental/Arial Italic.ttf"
FONT_MONO = "/System/Library/Fonts/Supplemental/Courier New.ttf"

try:
    pdfmetrics.registerFont(TTFont("Arial", FONT_REGULAR))
    pdfmetrics.registerFont(TTFont("Arial-Bold", FONT_BOLD))
    pdfmetrics.registerFont(TTFont("Arial-Italic", FONT_ITALIC))
    pdfmetrics.registerFont(TTFont("Courier", FONT_MONO))
except Exception as e:
    print(f"Uyarı: Sistem fontu yüklenemedi: {e}")


class NumberedCanvas(canvas.Canvas):
    """İki geçişli dinamik sayfa numaralandırıcı (Sayfa X / Y)"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, total_pages):
        self.saveState()
        self.setFont("Arial", 8)
        self.setFillColor(colors.HexColor("#555555"))

        if self._pageNumber > 1:
            self.drawString(36, 810, "SpaceTeknopoliVision | Bütünsel Mimari ve Dokümantasyon Külliyatı")
            self.setStrokeColor(colors.HexColor("#CCCCCC"))
            self.setLineWidth(0.5)
            self.line(36, 804, 559, 804)

        page_str = f"Sayfa {self._pageNumber} / {total_pages}"
        self.drawRightString(559, 24, page_str)
        self.drawString(36, 24, "Gizli - SpaceTeknopoliVision Tüm Hakları Saklıdır © 2026")
        self.setStrokeColor(colors.HexColor("#CCCCCC"))
        self.setLineWidth(0.5)
        self.line(36, 34, 559, 34)
        self.restoreState()


def safe_format_text(text: str) -> str:
    """HTML karakterlerini kaçırır ve çiftli **bold** kısımları güvenle <b>..</b> yapar."""
    escaped = html.escape(text)
    parts = escaped.split("**")
    if len(parts) > 1 and len(parts) % 2 == 1:
        res = []
        for i, part in enumerate(parts):
            if i % 2 == 1:
                res.append(f"<b>{part}</b>")
            else:
                res.append(part)
        return "".join(res)
    # Eğer tek sayıda ** varsa veya format bozuksa düz metin olarak ver
    return escaped.replace("**", "")


def merge_all_markdowns(workspace: str, out_md_path: str) -> list:
    """Tüm markdown dosyalarını tespit eder ve tek dosyada birleştirir."""
    # Döngüye girmemek için varsa eski hedef dosya baştan silinir
    if os.path.exists(out_md_path):
        os.remove(out_md_path)
        print(f"Eski birleştirilmiş MD silindi: {out_md_path}")

    md_files = []

    # Proje içindeki MD'ler
    for root, dirs, files in os.walk(workspace):
        if any(skip in root for skip in [".git", "__pycache__", ".pytest_cache"]):
            continue
        for f in sorted(files):
            if f.endswith(".md") or f.endswith(".MD"):
                p = os.path.join(root, f)
                if os.path.basename(p) == os.path.basename(out_md_path):
                    continue
                md_files.append(p)

    md_files.sort()

    # Artifact / Planlama dizini
    artifact_dir = "/Users/denizhan/.gemini/antigravity/brain/c0f1cd4b-f4f2-46a9-95f3-f8448f2a982d"
    if os.path.exists(artifact_dir):
        art_files = sorted(glob.glob(os.path.join(artifact_dir, "*.md")))
        md_files.extend(art_files)

    print(f"Toplam bulunan MD dosya sayısı: {len(md_files)}")

    with open(out_md_path, "w", encoding="utf-8") as outfile:
        for fpath in md_files:
            rel = os.path.relpath(fpath, workspace) if fpath.startswith(workspace) else os.path.basename(fpath)
            outfile.write(f"\n\n<!-- ======================================================================= -->\n")
            outfile.write(f"<!-- DOSYA: {rel} -->\n")
            outfile.write(f"<!-- ======================================================================= -->\n\n")
            try:
                with open(fpath, "r", encoding="utf-8", errors="replace") as infile:
                    outfile.write(infile.read())
            except Exception as e:
                outfile.write(f"\n[HATA: Dosya okunamadi: {e}]\n")

    size_mb = os.path.getsize(out_md_path) / (1024 * 1024)
    with open(out_md_path, "r", encoding="utf-8") as f:
        line_count = sum(1 for _ in f)

    print(f"MD başarıyla oluşturuldu: {out_md_path} ({size_mb:.2f} MB, {line_count} satır)")
    return md_files


def convert_markdown_to_pdf(md_path: str, out_pdf_path: str):
    """Birleştirilmiş Markdown içeriğini ReportLab ile yüksek kaliteli PDF'e dönüştürür."""
    if os.path.exists(out_pdf_path):
        os.remove(out_pdf_path)
        print(f"Eski PDF silindi: {out_pdf_path}")

    print("PDF oluşturuluyor...")
    t0 = time.time()

    doc = SimpleDocTemplate(
        out_pdf_path,
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['Normal'],
        fontName='Arial',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#1A1A1A"),
        spaceAfter=3
    )

    h1_style = ParagraphStyle(
        'DocH1',
        parent=styles['Heading1'],
        fontName='Arial-Bold',
        fontSize=15,
        leading=18,
        textColor=colors.HexColor("#0D3B66"),
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'DocH2',
        parent=styles['Heading2'],
        fontName='Arial-Bold',
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#005F73"),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )

    h3_style = ParagraphStyle(
        'DocH3',
        parent=styles['Heading3'],
        fontName='Arial-Bold',
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#0A9396"),
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True
    )

    bullet_style = ParagraphStyle(
        'DocBullet',
        parent=body_style,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=2
    )

    code_style = ParagraphStyle(
        'DocCode',
        fontName='Courier',
        fontSize=7,
        leading=9,
        textColor=colors.HexColor("#222222"),
        spaceAfter=2
    )

    story = []

    # Başlık
    story.append(Paragraph("SpaceTeknopoliVision", h1_style))
    story.append(Paragraph("Bütünsel Mimari ve Dokümantasyon Külliyatı (Master Dokümantasyon)", h2_style))
    story.append(Paragraph(f"Tarih: {time.strftime('%d.%m.%Y')} | Tüm Planlar, Spesifikasyonlar ve Kod Kılavuzları", body_style))
    story.append(Spacer(1, 10))

    with open(md_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    in_code_block = False
    code_lines = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code_block:
                in_code_block = False
                code_text = html.escape("\n".join(code_lines))
                story.append(Preformatted(code_text, code_style))
                code_lines = []
            else:
                in_code_block = True
                code_lines = []
            continue

        if in_code_block:
            code_lines.append(line.rstrip("\r\n"))
            continue

        if not stripped:
            continue

        if stripped in ("---", "===", "___") or stripped.startswith("==="):
            story.append(Spacer(1, 4))
            continue

        # Başlıklar
        if stripped.startswith("# "):
            clean = html.escape(stripped[2:].strip().replace("*", ""))
            story.append(Spacer(1, 10))
            story.append(Paragraph(clean, h1_style))
        elif stripped.startswith("## "):
            clean = html.escape(stripped[3:].strip().replace("*", ""))
            story.append(Spacer(1, 8))
            story.append(Paragraph(clean, h2_style))
        elif stripped.startswith("### "):
            clean = html.escape(stripped[4:].strip().replace("*", ""))
            story.append(Spacer(1, 6))
            story.append(Paragraph(clean, h3_style))
        elif stripped.startswith("#### "):
            clean = html.escape(stripped[5:].strip().replace("*", ""))
            story.append(Paragraph(f"<b>{clean}</b>", h3_style))
        elif stripped.startswith("- ") or stripped.startswith("* "):
            clean = safe_format_text(stripped[2:].strip())
            try:
                story.append(Paragraph(f"&bull; {clean}", bullet_style))
            except Exception:
                story.append(Paragraph(f"&bull; {html.escape(stripped[2:].strip())}", bullet_style))
        else:
            clean = safe_format_text(stripped)
            try:
                story.append(Paragraph(clean, body_style))
            except Exception:
                story.append(Paragraph(html.escape(stripped), body_style))

    print(f"Toplam {len(story)} akış elemanı oluşturuldu. PDF derleniyor...")
    doc.build(story, canvasmaker=NumberedCanvas)
    t1 = time.time()
    pdf_size_mb = os.path.getsize(out_pdf_path) / (1024 * 1024)
    print(f"PDF başarıyla oluşturuldu: {out_pdf_path} ({pdf_size_mb:.2f} MB, {t1 - t0:.1f} sn)")


def main():
    parser = argparse.ArgumentParser(description="SpaceTeknopoliVision Markdown & PDF Birleştirici")
    parser.add_argument("--pdf", action="store_true", help="Birleştirilen MD'den PDF de üret")
    args = parser.parse_args()

    workspace = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_md = os.path.join(workspace, "SPACETEK_NOPOLIVISION_TUM_MIMARI_VE_DOKUMANTASYON.md")
    out_pdf = os.path.join(workspace, "SPACETEK_NOPOLIVISION_TUM_MIMARI_VE_DOKUMANTASYON.pdf")

    merge_all_markdowns(workspace, out_md)

    if args.pdf:
        convert_markdown_to_pdf(out_md, out_pdf)


if __name__ == "__main__":
    main()
