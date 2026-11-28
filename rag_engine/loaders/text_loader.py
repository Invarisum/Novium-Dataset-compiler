from pathlib import Path
import logging
from .base import BaseLoader, Document
from ..utils.helpers import clean_text

logger = logging.getLogger("rag_engine")

class TextLoader(BaseLoader):
    supported_exts = {".txt",".md",".markdown",".rst",".log",".csv",".json",".yaml",".yml",".toml",".ini",".cfg"}
    def load(self, path: Path):
        # try utf-8, then chardet, then latin1
        text=""
        for enc in ["utf-8", "utf-8-sig", "latin-1"]:
            try:
                text = path.read_text(encoding=enc)
                break
            except: continue
        if not text:
            try:
                import chardet
                raw = path.read_bytes()
                det = chardet.detect(raw)
                enc = det.get("encoding") or "utf-8"
                text = raw.decode(enc, errors="ignore")
            except:
                text = path.read_bytes().decode("utf-8", errors="ignore")
        text = clean_text(text)
        if not text:
            return []
        # for json/csv, keep structured hint
        meta={"ext": path.suffix}
        if path.suffix.lower() in (".json",".yaml",".yml",".toml"):
            meta["structured"]=True
        return [Document(content=text, source=str(path), doc_type="notes", title=path.name, metadata=meta)]
