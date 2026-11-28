from pathlib import Path
import logging
from .base import BaseLoader, Document
from ..utils.helpers import clean_text

logger = logging.getLogger("rag_engine")

class EpubLoader(BaseLoader):
    supported_exts = {".epub",".mobi",".azw",".azw3"}
    def load(self, path: Path):
        text_parts=[]; title=path.name
        try:
            import ebooklib
            from ebooklib import epub
            from bs4 import BeautifulSoup
            book = epub.read_epub(str(path))
            try: title = book.get_metadata("DC", "title")[0][0] if book.get_metadata("DC","title") else path.name
            except: pass
            for item in book.get_items():
                if item.get_type() == ebooklib.ITEM_DOCUMENT:
                    try:
                        soup = BeautifulSoup(item.get_content(), "lxml")
                        t=clean_text(soup.get_text(separator="\n"))
                        if t and len(t)>30:
                            text_parts.append(t)
                        if len(text_parts)>200:
                            break
                    except: continue
        except ImportError:
            # zip fallback
            try:
                import zipfile
                from bs4 import BeautifulSoup
                with zipfile.ZipFile(str(path)) as z:
                    for name in z.namelist():
                        if name.endswith((".html",".xhtml",".htm")):
                            try:
                                html=z.read(name).decode("utf-8", errors="ignore")
                                soup=BeautifulSoup(html, "lxml")
                                t=clean_text(soup.get_text(separator="\n"))
                                if t and len(t)>50:
                                    text_parts.append(t)
                            except: continue
            except Exception as e:
                logger.warning(f"epub {path.name}: {e}")
                return []
        except Exception as e:
            logger.warning(f"epub {path.name}: {e}")
            if not text_parts: return []
        full=clean_text("\n\n".join(text_parts))
        if not full or len(full)<50:
            return []
        # truncate huge books
        if len(full) > 800000:
            full=full[:800000]+"\n\n[truncated]"
        return [Document(content=full, source=str(path), doc_type="book", title=title, metadata={"chapters": len(text_parts)}, pages=text_parts)]
