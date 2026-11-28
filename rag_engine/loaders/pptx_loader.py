from pathlib import Path
import logging
import subprocess, shutil, tempfile, os
from .base import BaseLoader, Document
from ..utils.helpers import clean_text

logger = logging.getLogger("rag_engine")

class PptxLoader(BaseLoader):
    supported_exts = {".pptx",".ppt"}

    def _fallback_ppt(self, path: Path) -> str:
        """Try to extract text from legacy .ppt using libreoffice headless conversion."""
        tmpdir = tempfile.mkdtemp()
        try:
            # convert to pdf then extract text, or directly to txt if supported
            subprocess.run(
                ["libreoffice", "--headless", "--convert-to", "pdf", "--outdir", tmpdir, str(path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            pdf_file = Path(tmpdir) / path.stem.with_suffix(".pdf")
            if pdf_file.exists():
                # use pikepdf? but we avoid extra deps; just return empty for now, log
                logger.debug("libreoffice converted .ppt to pdf, but PDF text extraction not implemented without pikepdf")
                return ""
        except Exception as e:
            logger.debug(f"libreoffice fallback for .ppt failed: {e}")
        finally:
            try:
                shutil.rmtree(tmpdir, ignore_errors=True)
            except Exception:
                pass
        return ""

    def load(self, path: Path):
        if path.suffix.lower() == ".ppt":
            text = self._fallback_ppt(path)
            if text.strip():
                return [
                    Document(
                        content=text,
                        source=str(path),
                        doc_type="ppt",
                        title=path.name,
                        metadata={},
                    )
                ]
            logger.warning(f"Could not extract text from legacy ppt {path.name}")
            return []

        try:
            from pptx import Presentation
        except ImportError:
            raise ImportError("pip install python-pptx")

        try:
            prs = Presentation(str(path))
        except Exception as e:
            logger.warning(f"pptx {path.name}: {e}")
            return []
        slides = []; full_parts = []
        for idx, slide in enumerate(prs.slides):
            if hasattr(slide, "slide_id"):
                # skip hidden? presentation doesn't expose easily
                pass
            texts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    t = shape.text.strip()
                    if t:
                        texts.append(t)
                if shape.has_table:
                    for row in shape.table.rows:
                        cells = [c.text.strip() for c in row.cells if c.text.strip()]
                        if cells:
                            texts.append(" | ".join(cells))
                # notes
                try:
                    if shape.has_text_frame and shape.name == "Notes":
                        texts.append(shape.text)
                except: pass
            # slide notes
            try:
                if slide.has_notes_slide:
                    notes = slide.notes_slide.placeholders[1].text.strip() if len(slide.notes_slide.placeholders) > 1 else ""
                    if notes:
                        texts.append(f"[Notes] {notes}")
            except: pass
            slide_text = clean_text("\n".join(texts))
            slides.append(slide_text)
            if slide_text:
                full_parts.append(f"[Slide {idx+1}]\n{slide_text}")
        text = clean_text("\n\n".join(full_parts))
        if not text:
            return []
        return [
            Document(
                content=text,
                source=str(path),
                doc_type="pptx",
                title=path.name,
                metadata={"slides": len(slides)},
                pages=slides,
            )
        ]