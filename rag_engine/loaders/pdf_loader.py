from pathlib import Path
import logging
from .base import BaseLoader, Document
from ..utils.helpers import clean_text

logger = logging.getLogger("rag_engine")

class PdfLoader(BaseLoader):
    supported_exts = {".pdf"}
    def load(self, path: Path):
        text_per_page=[]; full=""
        # 1) pymupdf
        try:
            import fitz
            doc = fitz.open(str(path))
            if doc.is_encrypted:
                try: doc.authenticate("")
                except: pass
            for i, page in enumerate(doc):
                try:
                    t = clean_text(page.get_text("text"))
                    # also try table extraction via get_text with blocks if empty
                    if not t:
                        blocks = page.get_text("blocks")
                        t = clean_text("\n".join([b[4] for b in blocks if len(b)>4]))
                except Exception as e:
                    t=""
                    logger.debug(f"pdf pymupdf page {i}: {e}")
                text_per_page.append(t)
                full += t + "\n\n"
            # metadata
            meta_title=""
            try: meta_title = doc.metadata.get("title") or path.name
            except: meta_title=path.name
            doc.close()
            if any(t.strip() for t in text_per_page):
                full = clean_text(full)
                # OCR fallback for scanned pages (empty)
                if len(full.strip()) < 50:
                    ocr = self._ocr_fallback(path, text_per_page)
                    if ocr:
                        full = ocr
                        text_per_page = ocr.split("\n\n")
                if not full.strip():
                    return []
                return [Document(content=full, source=str(path), doc_type="pdf", title=meta_title, metadata={"pages": len(text_per_page), "engine":"pymupdf"}, pages=text_per_page)]
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"pymupdf failed {e}, fallback pypdf")
        # 2) pypdf
        if not any(text_per_page):
            text_per_page=[]
            full=""
            try:
                from pypdf import PdfReader
                reader = PdfReader(str(path))
                if reader.is_encrypted:
                    try: reader.decrypt("")
                    except: pass
                for p in reader.pages:
                    try: t = clean_text(p.extract_text() or "")
                    except: t=""
                    text_per_page.append(t)
                    full += t + "\n\n"
                full = clean_text(full)
                title=""
                try: title = reader.metadata.title or path.name
                except: title=path.name
                if len(full.strip()) < 50:
                    ocr = self._ocr_fallback(path, text_per_page)
                    if ocr:
                        full=ocr
                if not full.strip():
                    return []
                return [Document(content=full, source=str(path), doc_type="pdf", title=title, metadata={"pages": len(reader.pages), "engine":"pypdf"}, pages=text_per_page)]
            except ImportError:
                raise ImportError("Need pymupdf or pypdf: pip install pymupdf pypdf")
            except Exception as e:
                logger.warning(f"pdf {path.name}: {e}")
                if not full.strip():
                    return []
        full = clean_text(full)
        if not full.strip():
            return []
        return [Document(content=full, source=str(path), doc_type="pdf", title=path.name, metadata={"pages": len(text_per_page), "engine":"unknown"}, pages=text_per_page)]

    def _ocr_fallback(self, path: Path, pages):
        # if all pages empty, try OCR via pytesseract + pdf as images (if poppler not available, skip)
        if any(p.strip() for p in pages):
            return None
        try:
            from PIL import Image
            import pytesseract, fitz
            doc = fitz.open(str(path))
            ocr_pages=[]
            for i, page in enumerate(doc):
                if i>=3: break  # limit to 3 pages for speed
                pix = page.get_pixmap(dpi=150)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                txt = pytesseract.image_to_string(img)
                txt = clean_text(txt)
                if txt: ocr_pages.append(txt)
            doc.close()
            if ocr_pages:
                logger.info(f"pdf OCR fallback recovered {len(ocr_pages)} pages")
                return clean_text("\n\n".join(ocr_pages))
        except Exception as e:
            logger.debug(f"pdf OCR fallback failed: {e}")
        return None
