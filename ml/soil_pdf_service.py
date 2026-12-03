"""Soil Test Report PDF extraction, OCR fallback, and unit normalization pipeline."""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

# Global lazy-loaded OCR reader
_easyocr_reader = None


def get_ocr_reader():
    """Lazy initialization of EasyOCR reader to optimize startup time.

    Uses centralized GPU config with automatic CPU fallback if GPU init fails.
    """
    global _easyocr_reader
    if _easyocr_reader is None:
        try:
            import easyocr

            from config import OCR_ENABLE_GPU, is_cuda_available

            want_gpu = bool(OCR_ENABLE_GPU and is_cuda_available())
            try:
                _easyocr_reader = easyocr.Reader(["en"], gpu=want_gpu)
            except Exception as gpu_exc:
                if want_gpu:
                    logger.warning(
                        "Soil EasyOCR GPU init failed (%s); retrying on CPU.", gpu_exc
                    )
                    _easyocr_reader = easyocr.Reader(["en"], gpu=False)
                else:
                    raise
        except Exception:
            _easyocr_reader = False
    return _easyocr_reader if _easyocr_reader is not False else None


class SoilReportExtractor:
    """
    Extracts, normalizes, and validates soil nutrient parameters from PDF reports.
    
    Prioritizes observed test results from report tables and key-value fields.
    Does NOT reject or warn on values based on hardcoded agricultural 'standard ranges'.
    """

    # Parameter alias definitions mapped to canonical feature keys
    PARAMETER_ALIASES: dict[str, list[str]] = {
        "N": [
            r"available\s+nitrogen",
            r"avail\.?\s*n",
            r"total\s+nitrogen",
            r"nitrogen",
            r"\bn\b",
        ],
        "P": [
            r"available\s+phosphorus",
            r"avail\.?\s*p",
            r"available\s+phosphate",
            r"phosphorus",
            r"phosphate",
            r"\bp\b",
        ],
        "K": [
            r"available\s+potassium",
            r"avail\.?\s*k",
            r"available\s+potash",
            r"potassium",
            r"potash",
            r"\bk\b",
        ],
        "ph": [
            r"soil\s*reaction",
            r"soil\s*ph",
            r"reaction\s*\(?ph\)?",
            r"\bph\b",
        ],
        "organic_carbon_g_kg": [
            r"organic\s+carbon",
            r"soil\s+organic\s+carbon",
            r"soc\b",
            r"o\.?c\.?",
        ],
        "organic_matter_pct": [
            r"organic\s+matter",
            r"som\b",
            r"o\.?m\.?",
        ],
        "electrical_conductivity_dS_m": [
            r"electrical\s+conductivity",
            r"conductivity",
            r"soluble\s+salts",
            r"salinity",
            r"e\.?c\.?",
        ],
        "soil_moisture_pct": [
            r"soil\s+moisture",
            r"moisture\s+content",
            r"moisture",
        ],
        "soil_temperature_c": [
            r"soil\s+temperature",
            r"soil\s+temp",
        ],
    }

    # Unit conversion factors to model canonical units
    UNIT_PATTERNS: dict[str, list[str]] = {
        "kg_ha": [r"kg/ha", r"kg\s*per\s*ha", r"kg\s+ha-1", r"kilograms?/hectare"],
        "kg_acre": [r"kg/acre", r"kg\s*per\s*acre", r"kg\s+acre-1"],
        "lb_acre": [r"lb/acre", r"lbs/acre", r"lb\s*per\s*acre", r"pounds?/acre"],
        "ppm": [r"ppm", r"mg/kg", r"mg\s*kg-1", r"parts\s*per\s*million"],
        "percent": [r"%", r"percent", r"pct"],
        "g_kg": [r"g/kg", r"g\s*kg-1", r"grams?/kg"],
        "mg_g": [r"mg/g", r"mg\s*g-1"],
        "ds_m": [r"ds/m", r"ds\s*m-1", r"decisiemens/m"],
        "ms_cm": [r"ms/cm", r"ms\s*cm-1", r"millisiemens/cm", r"mmhos/cm", r"mmho/cm"],
        "us_cm": [r"µs/cm", r"us/cm", r"microsiemens/cm", r"umhos/cm", r"umho/cm"],
    }

    IGNORED_TOKENS: set[str] = {
        "low", "medium", "high", "normal", "deficient", "sufficient",
        "neutral", "alkaline", "acidic", "moderately", "very", "saline",
        "non-saline", "toxic", "adequate", "critical", "-", "--", "nil", "na", "n/a", "test", "result"
    }

    METHOD_KEYWORDS: list[str] = [
        "meter", "method", "flame", "permanganate", "walkley", "calculated", "suspension", "chromic", "spectrophotometer"
    ]

    @staticmethod
    def sanitize_text(text: str) -> str:
        """
        Sanitize text by removing chemical formulas, dilutions/ratios with colons,
        and parenthetical method notes so they do not produce false digit extractions
        (e.g., preventing (P2O5) -> 2, (K2O) -> 2, (1:2.5) -> 1 or 2.5).
        """
        cleaned = text
        # Remove ratios with colons inside parentheses or brackets: (1:2.5), (1:2), (1:5), [1:2.5]
        cleaned = re.sub(r"[\(\[\{]\s*\d+\s*:\s*\d+(?:\.\d+)?(?:\s+[a-zA-Z]+)?\s*[\)\]\}]", " ", cleaned)
        # Remove standalone ratio like 1:2.5 or 1:2
        cleaned = re.sub(r"\b\d+\s*:\s*\d+(?:\.\d+)?\b", " ", cleaned)
        # Remove chemical formulas in parentheses: (P2O5), (K2O), (NO3-N), (NH4-N), (CaCl2), (H2O), (N), (P), (K), (OC), (OM), (EC), (SOC), (SOM)
        cleaned = re.sub(r"\(\s*(?:P2O5|K2O|NO3-N|NH4-N|CaCl2|H2O|N|P|K|OC|OM|EC|SOC|SOM)\s*\)", " ", cleaned, flags=re.IGNORECASE)
        # Replace standalone P2O5 and K2O in labels
        cleaned = re.sub(r"\bP2O5\b", "Phosphate", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bK2O\b", "Potash", cleaned, flags=re.IGNORECASE)
        return cleaned

    def extract_from_pdf(self, pdf_source: str | Path | bytes) -> dict[str, Any]:
        """
        Extract soil parameters from a PDF (filepath or bytes).
        Prioritizes structured tables; falls back to text patterns and OCR.
        """
        raw_text, tables, method = self._extract_raw_content(pdf_source)

        extracted_raw: dict[str, dict[str, Any]] = {}
        # Strategy 1: Extract from structured tables (highest precision)
        self._extract_from_tables(tables, extracted_raw)
        # Strategy 2: Extract from text lines and patterns for un-tabled sections
        self._extract_from_text(raw_text, extracted_raw)

        # Handle Organic Matter -> Organic Carbon derivation if only OM was found
        if "organic_matter_pct" in extracted_raw and "organic_carbon_g_kg" not in extracted_raw:
            om_raw = extracted_raw["organic_matter_pct"]["raw_value"]
            # OM % = OC % * 1.724 => OC (g/kg) = (OM / 1.724) * 10
            oc_calculated = round((om_raw / 1.724) * 10.0, 2)
            extracted_raw["organic_carbon_g_kg"] = {
                "raw_value": oc_calculated,
                "raw_unit": "g/kg",
                "confidence": 0.92,
                "source": f"Derived from Organic Matter ({om_raw}%)",
            }

        # Normalize units and perform basic technical validation
        normalized_data: dict[str, float] = {}
        field_details: dict[str, dict[str, Any]] = {}
        warnings: list[str] = []

        critical_fields = ["N", "P", "K", "ph"]
        missing_critical: list[str] = []

        # Parameters to include in report
        all_params = [
            "N", "P", "K", "ph", "organic_carbon_g_kg", "organic_matter_pct",
            "electrical_conductivity_dS_m", "soil_moisture_pct", "soil_temperature_c"
        ]

        for param in all_params:
            if param in extracted_raw:
                raw_item = extracted_raw[param]
                raw_val = raw_item["raw_value"]
                raw_unit = raw_item.get("raw_unit")

                # Basic technical validation
                if raw_val is None or not isinstance(raw_val, (int, float)):
                    warnings.append(f"Invalid non-numeric value for {param}.")
                    continue

                norm_val, norm_unit, note = self._normalize_unit(param, raw_val, raw_unit)

                if norm_val is not None:
                    normalized_data[param] = round(float(norm_val), 3)

                label_map = {
                    "N": "Nitrogen",
                    "P": "Phosphorus",
                    "K": "Potassium",
                    "ph": "Soil pH",
                    "organic_carbon_g_kg": "Organic Carbon",
                    "organic_matter_pct": "Organic Matter",
                    "electrical_conductivity_dS_m": "Electrical Conductivity",
                    "soil_moisture_pct": "Soil Moisture",
                    "soil_temperature_c": "Soil Temperature",
                }

                field_details[param] = {
                    "label": label_map.get(param, param),
                    "original_value": raw_val,
                    "original_unit": raw_unit or "detected from context",
                    "normalized_value": normalized_data.get(param),
                    "normalized_unit": norm_unit,
                    "confidence": raw_item.get("confidence", 0.95),
                    "status": "extracted",
                    "source": raw_item.get("source", "report"),
                    "note": note,
                }
            else:
                label_map = {
                    "N": "Nitrogen",
                    "P": "Phosphorus",
                    "K": "Potassium",
                    "ph": "Soil pH",
                    "organic_carbon_g_kg": "Organic Carbon",
                    "organic_matter_pct": "Organic Matter",
                    "electrical_conductivity_dS_m": "Electrical Conductivity",
                    "soil_moisture_pct": "Soil Moisture",
                    "soil_temperature_c": "Soil Temperature",
                }
                lbl = label_map.get(param, param)
                if param in critical_fields:
                    missing_critical.append(lbl)
                field_details[param] = {
                    "label": lbl,
                    "original_value": None,
                    "original_unit": None,
                    "normalized_value": None,
                    "normalized_unit": "",
                    "confidence": 0.0,
                    "status": "missing",
                    "note": f"{lbl} could not be detected from the report.",
                }

        is_valid = len(missing_critical) == 0

        # Construct farmer-friendly status message
        if is_valid:
            message = "✓ Soil report successfully processed"
        else:
            missing_names = ", ".join(missing_critical)
            message = f"Essential soil nutrients missing: {missing_names}. Please check your report."

        return {
            "success": True,
            "is_valid": is_valid,
            "message": message,
            "extraction_method": method,
            "extracted_soil_data": normalized_data,
            "field_details": field_details,
            "missing_critical_fields": missing_critical,
            "warnings": warnings,
            "raw_text_snippet": raw_text[:300].strip() if raw_text else "",
        }

    def _extract_raw_content(
        self, pdf_source: str | Path | bytes
    ) -> tuple[str, list[list[list[str]]], str]:
        """Extract text and tables from PDF, using OCR fallback for scanned pages."""
        text_chunks: list[str] = []
        tables: list[list[list[str]]] = []
        is_scanned = False

        # 1. Try PyMuPDF (fitz)
        try:
            try:
                import pymupdf as fitz  # PyMuPDF >= 1.24
            except ImportError:
                import fitz  # PyMuPDF legacy import

            if isinstance(pdf_source, (str, Path)):
                doc = fitz.open(str(pdf_source))
            else:
                doc = fitz.open(stream=pdf_source, filetype="pdf")

            for page in doc:
                t = page.get_text()
                if t.strip():
                    text_chunks.append(t)

            total_chars = sum(len(c.strip()) for c in text_chunks)
            if total_chars < 30:  # Scanned or image-only PDF
                is_scanned = True
                ocr_text = self._run_ocr_on_fitz_doc(doc)
                if ocr_text.strip():
                    text_chunks.append(ocr_text)

            doc.close()
        except Exception as exc:
            logger.debug("PyMuPDF extraction note: %s", exc)

        # 2. Extract tables via pdfplumber
        try:
            import pdfplumber

            pdf_obj = (
                pdf_source
                if isinstance(pdf_source, (str, Path))
                else io.BytesIO(pdf_source)
            )
            with pdfplumber.open(pdf_obj) as plumber_pdf:
                for page in plumber_pdf.pages:
                    extracted_tbls = page.extract_tables()
                    if extracted_tbls:
                        tables.extend(extracted_tbls)
                    # Supplement text if fitz was unavailable
                    if not text_chunks:
                        p_text = page.extract_text()
                        if p_text:
                            text_chunks.append(p_text)
        except Exception as exc:
            logger.debug("pdfplumber table extraction note: %s", exc)

        combined_text = "\n".join(text_chunks)
        method = "ocr_scanned_pdf" if is_scanned else ("table_and_text_pdf" if tables else "text_pdf")
        return combined_text, tables, method

    def _run_ocr_on_fitz_doc(self, doc) -> str:
        """Render PDF pages to PIL images and execute OCR."""
        ocr_reader = get_ocr_reader()
        if not ocr_reader:
            return ""

        extracted_lines: list[str] = []
        import numpy as np

        for page_idx, page in enumerate(doc):
            if page_idx >= 3:
                break
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            np_img = np.array(img)
            results = ocr_reader.readtext(np_img)
            page_text = "\n".join([res[1] for res in results])
            extracted_lines.append(page_text)

        return "\n".join(extracted_lines)

    def _extract_from_tables(
        self,
        tables: list[list[list[str]]],
        extracted_raw: dict[str, dict[str, Any]],
    ) -> None:
        """
        Parse structured table rows for nutrient names, values, and units.
        Strictly searches in cells following the matched label cell.
        """
        for table in tables:
            for row in table:
                if not row or len(row) < 2:
                    continue
                cleaned_cells = [str(c).strip() if c is not None else "" for c in row]

                for param, alias_list in self.PARAMETER_ALIASES.items():
                    if param in extracted_raw:
                        continue
                    for alias in alias_list:
                        matched_idx = -1
                        for idx, cell in enumerate(cleaned_cells):
                            cell_clean = self.sanitize_text(cell)
                            if re.search(r"\b" + alias + r"\b", cell_clean, re.IGNORECASE):
                                matched_idx = idx
                                break

                        if matched_idx != -1:
                            # Look strictly in cells following the matched parameter label cell
                            for cand_idx in range(matched_idx + 1, len(cleaned_cells)):
                                candidate = cleaned_cells[cand_idx]
                                cand_s = self.sanitize_text(candidate).strip()
                                if not cand_s or cand_s.lower() in self.IGNORED_TOKENS:
                                    continue
                                if any(m in cand_s.lower() for m in self.METHOD_KEYWORDS):
                                    continue

                                num_m = re.search(r"([0-9]+(?:\.[0-9]+)?)", cand_s)
                                if num_m:
                                    try:
                                        val = float(num_m.group(1))
                                        unit = self._detect_unit_string(cand_s)
                                        # Also inspect subsequent cell if unit wasn't in value cell
                                        if not unit and (cand_idx + 1) < len(cleaned_cells):
                                            next_cell = cleaned_cells[cand_idx + 1]
                                            unit = self._detect_unit_string(next_cell)

                                        extracted_raw[param] = {
                                            "raw_value": val,
                                            "raw_unit": unit,
                                            "confidence": 0.98,
                                            "source": f"Table: {cleaned_cells[matched_idx]} -> {candidate}",
                                        }
                                        break
                                    except ValueError:
                                        pass
                        if param in extracted_raw:
                            break

    def _is_any_parameter_label(self, sanitized_line: str) -> bool:
        """Return True if a line matches any known soil parameter label."""
        for alias_list in self.PARAMETER_ALIASES.values():
            for alias in alias_list:
                if re.search(r"\b" + alias + r"\b", sanitized_line, re.IGNORECASE):
                    return True
        return False

    def _extract_from_text(
        self,
        text: str,
        extracted_raw: dict[str, dict[str, Any]],
    ) -> None:
        """Parse un-tabled text lines with delimiter and pattern intelligence."""
        lines = text.split("\n")

        for idx, raw_line in enumerate(lines):
            line_str = raw_line.strip()
            if not line_str:
                continue
            sanitized_line = self.sanitize_text(line_str)

            # Strategy 1: Check pipe-delimited lines (ASCII table format)
            if "|" in sanitized_line:
                cells = [p.strip() for p in sanitized_line.split("|")]
                for param, alias_list in self.PARAMETER_ALIASES.items():
                    if param in extracted_raw:
                        continue
                    for alias in alias_list:
                        matched_idx = -1
                        for idx, cell in enumerate(cells):
                            if re.search(r"\b" + alias + r"\b", cell, re.IGNORECASE):
                                matched_idx = idx
                                break
                        if matched_idx != -1:
                            for cand_idx in range(matched_idx + 1, len(cells)):
                                cand_s = cells[cand_idx].strip()
                                if not cand_s or cand_s.lower() in self.IGNORED_TOKENS:
                                    continue
                                if any(m in cand_s.lower() for m in self.METHOD_KEYWORDS):
                                    continue
                                num_m = re.search(r"([0-9]+(?:\.[0-9]+)?)", cand_s)
                                if num_m:
                                    try:
                                        val = float(num_m.group(1))
                                        unit = self._detect_unit_string(cand_s)
                                        if not unit and (cand_idx + 1) < len(cells):
                                            unit = self._detect_unit_string(cells[cand_idx + 1])
                                        extracted_raw[param] = {
                                            "raw_value": val,
                                            "raw_unit": unit,
                                            "confidence": 0.98,
                                            "source": f"Pipe Table: {line_str}",
                                        }
                                        break
                                    except ValueError:
                                        pass
                        if param in extracted_raw:
                            break
                continue

            # Strategy 2: Key-value lines and regex patterns
            for param, alias_list in self.PARAMETER_ALIASES.items():
                if param in extracted_raw:
                    continue

                for alias in alias_list:
                    if not re.search(r"\b" + alias + r"\b", sanitized_line, re.IGNORECASE):
                        continue

                    # Strategy 2A: Check key-value delimiter split (:, =, is)
                    found = False
                    for delim in [":", "=", "is"]:
                        if delim in sanitized_line:
                            parts = sanitized_line.split(delim, 1)
                            if re.search(r"\b" + alias + r"\b", parts[0], re.IGNORECASE):
                                num_match = re.search(r"([0-9]+(?:\.[0-9]+)?)", parts[1])
                                if num_match:
                                    try:
                                        val = float(num_match.group(1))
                                        unit = self._detect_unit_string(parts[1])
                                        extracted_raw[param] = {
                                            "raw_value": val,
                                            "raw_unit": unit,
                                            "confidence": 0.95,
                                            "source": f"Text: {line_str}",
                                        }
                                        found = True
                                        break
                                    except ValueError:
                                        pass
                    if found:
                        break

                    # Strategy 2B: Clean pattern match following alias
                    pattern = (
                        r"(?i)\b"
                        + alias
                        + r"\b[\s\:\-\=\|]+([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z/%°²³\-_]+)?"
                    )
                    match = re.search(pattern, sanitized_line)
                    if match:
                        try:
                            val = float(match.group(1))
                            raw_unit = match.group(2)
                            unit = self._detect_unit_string(raw_unit or "")
                            extracted_raw[param] = {
                                "raw_value": val,
                                "raw_unit": unit or raw_unit,
                                "confidence": 0.90,
                                "source": f"Pattern: {line_str}",
                            }
                            break
                        except ValueError:
                            pass

                    # Strategy 2C: Multi-line table cells (label on this line, value on next line)
                    if not re.search(r"\d", sanitized_line):
                        for offset in (1, 2):
                            if idx + offset >= len(lines):
                                break
                            next_raw = lines[idx + offset].strip()
                            if not next_raw:
                                continue
                            next_sanitized = self.sanitize_text(next_raw).strip()
                            if self._is_any_parameter_label(next_sanitized):
                                break
                            if any(m in next_sanitized.lower() for m in self.METHOD_KEYWORDS):
                                continue
                            next_match = re.match(
                                r"^([0-9]+(?:\.[0-9]+)?)(?:\s*([a-zA-Z/%°²³\-_]+(?:/[a-zA-Z]+)?))?",
                                next_sanitized,
                            )
                            if next_match:
                                try:
                                    val = float(next_match.group(1))
                                    unit = self._detect_unit_string(next_sanitized)
                                    extracted_raw[param] = {
                                        "raw_value": val,
                                        "raw_unit": unit,
                                        "confidence": 0.92,
                                        "source": f"Multiline: {line_str} -> {next_raw}",
                                    }
                                    found = True
                                    break
                                except ValueError:
                                    pass
                        if found:
                            break

    def _detect_unit_string(self, text_segment: str) -> str | None:
        """Identify unit string from surrounding text."""
        if not text_segment:
            return None
        text_lower = text_segment.lower()
        for unit_name, patterns in self.UNIT_PATTERNS.items():
            for pat in patterns:
                if re.search(pat, text_lower):
                    return unit_name
        return None

    def _normalize_unit(
        self, param: str, val: float, unit_detected: str | None
    ) -> tuple[float | None, str, str]:
        """
        Convert extracted value and unit to model's canonical training unit.
        
        Canonical Model Units:
        - N, P, K: kg/ha
        - ph: dimensionless (pH)
        - organic_carbon_g_kg: g/kg
        - organic_matter_pct: %
        - electrical_conductivity_dS_m: dS/m
        - soil_moisture_pct: %
        - soil_temperature_c: °C
        """
        if val is None:
            return None, "", "Value is None"

        unit = unit_detected or ""

        # ── 1. Nitrogen (N) ──────────────────────────────────────────────────
        if param == "N":
            if unit == "ppm":  # 1 ppm ~ 2.24 kg/ha in standard furrow slice
                return round(val * 2.24, 2), "kg/ha", f"Converted {val} ppm -> {round(val * 2.24, 2)} kg/ha"
            if unit == "kg_acre":
                return round(val * 2.47105, 2), "kg/ha", f"Converted {val} kg/acre -> {round(val * 2.47105, 2)} kg/ha"
            if unit == "lb_acre":
                return round(val * 1.12085, 2), "kg/ha", f"Converted {val} lb/acre -> {round(val * 1.12085, 2)} kg/ha"
            return round(val, 2), "kg/ha", "Standard kg/ha"

        # ── 2. Phosphorus (P) ────────────────────────────────────────────────
        if param == "P":
            if unit == "ppm":
                return round(val * 2.24, 2), "kg/ha", f"Converted {val} ppm -> {round(val * 2.24, 2)} kg/ha"
            if unit == "kg_acre":
                return round(val * 2.47105, 2), "kg/ha", f"Converted {val} kg/acre -> {round(val * 2.47105, 2)} kg/ha"
            if unit == "lb_acre":
                return round(val * 1.12085, 2), "kg/ha", f"Converted {val} lb/acre -> {round(val * 1.12085, 2)} kg/ha"
            return round(val, 2), "kg/ha", "Standard kg/ha"

        # ── 3. Potassium (K) ─────────────────────────────────────────────────
        if param == "K":
            if unit == "ppm":
                return round(val * 2.24, 2), "kg/ha", f"Converted {val} ppm -> {round(val * 2.24, 2)} kg/ha"
            if unit == "kg_acre":
                return round(val * 2.47105, 2), "kg/ha", f"Converted {val} kg/acre -> {round(val * 2.47105, 2)} kg/ha"
            if unit == "lb_acre":
                return round(val * 1.12085, 2), "kg/ha", f"Converted {val} lb/acre -> {round(val * 1.12085, 2)} kg/ha"
            return round(val, 2), "kg/ha", "Standard kg/ha"

        # ── 4. pH ────────────────────────────────────────────────────────────
        if param == "ph":
            return round(val, 2), "pH", "Soil pH scale"

        # ── 5. Organic Carbon (g/kg) ─────────────────────────────────────────
        if param == "organic_carbon_g_kg":
            # If reported as % (e.g., 1.03%), convert to g/kg (1% = 10 g/kg -> 10.3 g/kg)
            # If already in g/kg (e.g., 10.27 g/kg), preserve directly
            if unit == "percent" or (unit != "g_kg" and unit != "mg_g" and val <= 3.0):
                normalized = val * 10.0
                return round(normalized, 2), "g/kg", f"Converted {val}% OC -> {round(normalized, 2)} g/kg"
            return round(val, 2), "g/kg", f"{val} g/kg"

        # ── 6. Organic Matter (%) ────────────────────────────────────────────
        if param == "organic_matter_pct":
            return round(val, 2), "%", f"{val}% OM"

        # ── 7. Electrical Conductivity (dS/m) ────────────────────────────────
        if param == "electrical_conductivity_dS_m":
            # 1 dS/m = 1 mS/cm = 1000 µS/cm
            if unit == "us_cm" or val > 10.0:
                normalized = val / 1000.0
                return round(normalized, 3), "dS/m", f"Converted {val} µS/cm -> {round(normalized, 3)} dS/m"
            return round(val, 3), "dS/m", "Standard dS/m"

        # ── 8. Soil Moisture (%) ─────────────────────────────────────────────
        if param == "soil_moisture_pct":
            if val <= 1.0:  # fraction (e.g. 0.25 -> 25%)
                return round(val * 100.0, 1), "%", f"Converted fraction {val} -> {round(val * 100.0, 1)}%"
            return round(val, 1), "%", f"{val}%"

        # ── 9. Soil Temperature (°C) ─────────────────────────────────────────
        if param == "soil_temperature_c":
            if val > 60:  # Fahrenheit
                celsius = (val - 32.0) * 5.0 / 9.0
                return round(celsius, 1), "°C", f"Converted {val}°F -> {round(celsius, 1)}°C"
            return round(val, 1), "°C", f"{val}°C"

        return round(val, 2), "", "Default"


_extractor: SoilReportExtractor | None = None


def get_soil_extractor() -> SoilReportExtractor:
    """Singleton getter for SoilReportExtractor."""
    global _extractor
    if _extractor is None:
        _extractor = SoilReportExtractor()
    return _extractor
