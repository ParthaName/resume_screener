"""
Extract plain text from PDF uploads (e.g. Streamlit ``UploadedFile``).
"""

from __future__ import annotations

import io
from typing import BinaryIO

import pdfplumber


def extract_text_from_pdf(uploaded_file: BinaryIO) -> str:
    """
    Extract concatenated text from all pages of a PDF.

    ``uploaded_file`` should be a readable binary stream (Streamlit file uploader).
    """
    uploaded_file.seek(0)
    raw = uploaded_file.read()
    text_parts: list[str] = []
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts).strip()
