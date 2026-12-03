"""
Multi-tier PDF text and metadata extractor for AgroVision AI.
Supports PyMuPDF (fitz), PyPDF, and EasyOCR fallback for scanned/image PDFs.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger("AgroVision.Ingestion.PDFExtractor")

# Global lazy OCR reader instance
_easyocr_reader = None


def get_ocr_reader():
    """Lazy initialization of EasyOCR reader to avoid slow startup when not needed.

    Uses the centralized config GPU flag:
      - GPU if OCR_ENABLE_GPU is True (CUDA available + not disabled via env)
      - Falls back to CPU if GPU init fails for any reason.
    """
    global _easyocr_reader
    if _easyocr_reader is None:
        try:
            import easyocr

            from config import OCR_ENABLE_GPU, is_cuda_available

            want_gpu = bool(OCR_ENABLE_GPU and is_cuda_available())
            try:
                reader = easyocr.Reader(["en"], gpu=want_gpu)
                if want_gpu:
                    logger.info("EasyOCR initialized with GPU acceleration.")
                else:
                    logger.info("EasyOCR initialized on CPU (GPU disabled or unavailable).")
                _easyocr_reader = reader
            except Exception as gpu_exc:
                if want_gpu:
                    logger.warning(
                        "EasyOCR GPU init failed (%s); retrying on CPU.", gpu_exc
                    )
                    # Explicit fallback — retry with gpu=False
                    _easyocr_reader = easyocr.Reader(["en"], gpu=False)
                else:
                    raise
        except Exception as exc:
            logger.debug("EasyOCR unavailable: %s", exc)
            _easyocr_reader = False
    return _easyocr_reader if _easyocr_reader is not False else None


@dataclass
class ExtractedPage:
    """Represents text and metadata extracted from a single PDF page."""

    page_number: int  # 1-indexed
    text: str
    char_count: int
    extraction_method: str  # 'fitz_text', 'pypdf_text', 'ocr_image'


@dataclass
class ExtractedDocument:
    """Complete extraction result for a PDF document."""

    document_id: str
    path: Path
    relative_path: str
    filename: str
    pages: list[ExtractedPage]
    total_pages: int
    total_chars: int
    inferred_metadata: dict[str, Any]
    extraction_method: str
    document_hash: str = ""
    is_scanned: bool = False


# Canonical crop aliases to map query input terms to normalized knowledge base labels
CROP_DIR_ALIASES: dict[str, str] = {
    "bellpepper": "chili",
    "pepper bell": "chili",
    "chilli": "chili",
    "capsicum": "chili",
    "maize": "corn",
    "tapioca": "cassava",
    "gauva": "guava",
    "soyabean": "soybean",
}


def infer_document_metadata(
    pdf_path: Path,
    relative_path: str,
    first_pages_text: str = "",
) -> dict[str, Any]:
    """
    Dynamically infer metadata from folder path, filename, and header text.
    Does NOT require a hardcoded list of future documents.
    """
    rel_parts = Path(relative_path).parts
    crop = "unknown"
    crop_name = "Unknown"
    topic = "agricultural_guide"
    organization = "Agricultural Extension / Research"
    year = "unknown"

    # 1. Infer crop from directory structure: e.g. Crops/Rice/guide.pdf -> rice
    if len(rel_parts) >= 2:
        top_folder = rel_parts[0].lower()
        sub_folder = rel_parts[1].lower() if len(rel_parts) > 1 else ""
        if top_folder == "crops" and sub_folder:
            canonical_crop = CROP_DIR_ALIASES.get(sub_folder, sub_folder)
            crop = canonical_crop
            crop_name = rel_parts[1].capitalize()
        elif top_folder == "diseases":
            topic = "plant_pathology"
        elif top_folder == "general":
            crop = "multicrop"
            crop_name = "General"

    # 2. Extract title from filename
    title = pdf_path.stem.replace("_", " ").replace("-", " ").strip()
    title = re.sub(r"\s+", " ", title).title()

    # 3. Detect publication year from text or filename (4-digit year 1990-2030)
    year_match = re.search(r"\b(199\d|20[0-2]\d|2030)\b", title + " " + first_pages_text[:2000])
    if year_match:
        year = year_match.group(1)

    # 4. Detect organization from header text
    if first_pages_text:
        header_lower = first_pages_text[:1500].lower()
        if "icar" in header_lower or "indian council of agricultural research" in header_lower:
            organization = "ICAR (Indian Council of Agricultural Research)"
        elif "ministry of agriculture" in header_lower or "dppq&s" in header_lower or "niphm" in header_lower:
            organization = "Ministry of Agriculture & Farmers Welfare, GoI"
        elif "skuast" in header_lower:
            organization = "Directorate of Extension, SKUAST"
        elif "fao" in header_lower or "food and agriculture organization" in header_lower:
            organization = "FAO (Food and Agriculture Organization)"
        elif "tnaU" in first_pages_text[:1500] or "tamil nadu agricultural university" in header_lower:
            organization = "Tamil Nadu Agricultural University (TNAU)"
        elif "pau" in first_pages_text[:1500] or "punjab agricultural university" in header_lower:
            organization = "Punjab Agricultural University (PAU)"

    # 5. Detect disease/topic from text
    disease = "unknown"
    if "package of practices" in title.lower() or "pop" in title.lower():
        topic = "cultivation_practices"
    elif "ipm" in title.lower() or "integrated pest management" in title.lower():
        topic = "ipm_package"
    elif "fertilizer" in title.lower() or "nutrient" in title.lower():
        topic = "nutrient_management"
    elif "disease" in title.lower() or "pest" in title.lower():
        topic = "pest_and_disease_management"

    return {
        "document_title": title,
        "crop": crop,
        "crop_name": crop_name,
        "disease": disease,
        "topic": topic,
        "organization": organization,
        "year": str(year),
    }


class PDFExtractor:
    """Multi-tier PDF extractor with PyMuPDF, PyPDF, and EasyOCR fallback."""

    def __init__(self, enable_ocr: bool = True) -> None:
        self.enable_ocr = enable_ocr

    def extract_document(
        self,
        pdf_path: Path,
        relative_path: str,
        document_id: str,
        document_hash: str = "",
    ) -> ExtractedDocument:
        """
        Extract text page by page from PDF.

        Args:
            pdf_path: Path to PDF file.
            relative_path: Relative path within knowledge base.
            document_id: Deterministic SHA-256 document ID.
            document_hash: SHA-256 content hash for provenance/chunk metadata.

        Returns:
            ExtractedDocument: Complete structured pages and metadata.
        """
        pages: list[ExtractedPage] = []
        is_scanned_doc = False
        methods_used: set[str] = set()

        # Step 1: Try PyMuPDF (fitz)
        fitz_success = False
        try:
            import fitz  # PyMuPDF

            doc = fitz.open(str(pdf_path))
            for page_idx, page in enumerate(doc, start=1):
                raw_text = page.get_text()
                clean_text = raw_text.strip() if raw_text else ""

                if len(clean_text) >= 30:
                    pages.append(
                        ExtractedPage(
                            page_number=page_idx,
                            text=clean_text,
                            char_count=len(clean_text),
                            extraction_method="fitz_text",
                        )
                    )
                    methods_used.add("fitz_text")
                elif self.enable_ocr:
                    # Page has minimal text; attempt OCR on page rendering
                    ocr_text = self._ocr_fitz_page(page)
                    if ocr_text.strip():
                        pages.append(
                            ExtractedPage(
                                page_number=page_idx,
                                text=ocr_text.strip(),
                                char_count=len(ocr_text.strip()),
                                extraction_method="ocr_image",
                            )
                        )
                        methods_used.add("ocr_image")
                        is_scanned_doc = True
                    elif clean_text:
                        pages.append(
                            ExtractedPage(
                                page_number=page_idx,
                                text=clean_text,
                                char_count=len(clean_text),
                                extraction_method="fitz_text",
                            )
                        )
                        methods_used.add("fitz_text")
                elif clean_text:
                    pages.append(
                        ExtractedPage(
                            page_number=page_idx,
                            text=clean_text,
                            char_count=len(clean_text),
                            extraction_method="fitz_text",
                        )
                    )
                    methods_used.add("fitz_text")

            doc.close()
            fitz_success = True
        except Exception as exc:
            logger.debug("PyMuPDF note for '%s': %s", pdf_path.name, exc)

        # Step 2: Fallback to PyPDF if fitz failed completely
        if not fitz_success or not pages:
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(pdf_path))
                pages = []
                for page_idx, p in enumerate(reader.pages, start=1):
                    raw_text = p.extract_text() or ""
                    clean_text = raw_text.strip()
                    if clean_text:
                        pages.append(
                            ExtractedPage(
                                page_number=page_idx,
                                text=clean_text,
                                char_count=len(clean_text),
                                extraction_method="pypdf_text",
                            )
                        )
                        methods_used.add("pypdf_text")
            except Exception as exc:
                logger.error("PyPDF fallback failed for '%s': %s", pdf_path.name, exc)

        total_chars = sum(p.char_count for p in pages)
        header_text = "\n".join(p.text for p in pages[:2]) if pages else ""
        inferred_meta = infer_document_metadata(pdf_path, relative_path, header_text)

        method_str = "+".join(sorted(methods_used)) if methods_used else "failed"

        logger.info(
            "Extracted '%s': %d pages, %d chars, method='%s', crop='%s'",
            pdf_path.name,
            len(pages),
            total_chars,
            method_str,
            inferred_meta["crop"],
        )

        return ExtractedDocument(
            document_id=document_id,
            path=pdf_path,
            relative_path=relative_path,
            filename=pdf_path.name,
            pages=pages,
            total_pages=len(pages),
            total_chars=total_chars,
            inferred_metadata=inferred_meta,
            extraction_method=method_str,
            document_hash=document_hash,
            is_scanned=is_scanned_doc,
        )

    def _ocr_fitz_page(self, page) -> str:
        """Render a PyMuPDF page to image and perform OCR."""
        ocr_reader = get_ocr_reader()
        if not ocr_reader:
            return ""
        try:
            import numpy as np

            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            np_img = np.array(img)
            results = ocr_reader.readtext(np_img)
            return "\n".join(res[1] for res in results)
        except Exception as exc:
            logger.debug("Page OCR failed: %s", exc)
            return ""
