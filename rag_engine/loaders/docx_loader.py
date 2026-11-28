from pathlib import Path
import logging
import subprocess, shutil, tempfile, os
from .base import BaseLoader, Document
from ..utils.helpers import clean_text

logger = logging.getLogger("rag_engine")

class DocxLoader(BaseLoader):
    supported_exts = {".docx",".doc"}

    def _fallback_doc(self, path: Path) -> str:
        """Try to extract text from legacy .doc using antiword or libreoffice."""
        # try antiword
        if shutil.which("antiword"):
            try:
                raw = subprocess.check_output(
                    ["antiword", "-a", str(path)], stderr=subprocess.DEVNULL
                )
                return raw.decode("utf-8", errors="ignore")
            except Exception as e:
                logger.debug(f"antiword fallback failed: {e}")
        # try libreoffice headless convert to txt
        tmpdir = tempfile.mkdtemp()
        try:
            subprocess.run(
                ["libreoffice", "--headless", "--convert-to", "txt", "--outdir", tmpdir, str(path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            txt_files = list(Path(tmpdir).glob("*.txt"))
            if txt_files:
                text = txt_files[0].read_text(encoding="utf-8")
                return text
        except Exception as e:
            logger.debug(f"libreoffice fallback failed: {e}")
        finally:
            try:
                shutil.rmtree(tmpdir, ignore_errors=True)
            except Exception:
                pass
        return ""

    def load(self, path: Path):
        if path.suffix.lower() == ".doc":
            text = self._fallback_doc(path)
            if text.strip():
                return [
                    Document(
                        content=text,
                        source=str(path),
                        doc_type="doc",
                        title=path.name,
                        metadata={},
                    )
                ]
            logger.warning(f"Could not extract text from legacy doc {path.name}")
            return []

        try:
            import docx
        except ImportError:
            raise ImportError("pip install python-docx")

        try:
            d = docx.Document(str(path))
        except Exception as e:
            logger.warning(f"docx {path.name}: {e}")
            return []

        paras = []
        for p in d.paragraphs:
            t = p.text.strip()
            if t:
                paras.append(t)
        for table in d.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    paras.append(" | ".join(cells))
        # headers/footers
        try:
            for section in d.sections:
                for hf in [section.header, section.footer]:
                    if hf:
                        for p in hf.paragraphs:
                            t = p.text.strip()
                            if t and t not in paras:
                                paras.append(t)
        except: pass
        text = clean_text("\n\n".join(paras))
        if not text:
            return []
        title = path.name
        try:
            title = d.core_properties.title or path.name
        except: pass
        return [
            Document(
                content=text,
                source=str(path),
                doc_type="docx",
                title=title,
                metadata={"paragraphs": len(paras)},
            )
        ]