from pathlib import Path
import logging, fnmatch
from .base import BaseLoader, Document

logger = logging.getLogger("rag_engine")

LANG_MAP={".py":"python",".js":"javascript",".ts":"typescript",".jsx":"javascript",".tsx":"typescript",".java":"java",".cpp":"cpp",".c":"c",".h":"c",".hpp":"cpp",".cs":"csharp",".go":"go",".rs":"rust",".rb":"ruby",".php":"php",".swift":"swift",".kt":"kotlin",".scala":"scala",".sh":"bash",".bash":"bash",".ps1":"powershell",".sql":"sql",".html":"html",".css":"css",".scss":"scss",".vue":"vue",".r":"r",".m":"matlab",".lua":"lua",".dart":"dart",".json":"json",".xml":"xml",".yaml":"yaml",".yml":"yaml"}

IGNORE_DIRS={".git",".venv","venv","node_modules","__pycache__",".mypy_cache","dist","build","target",".idea",".vscode"}
IGNORE_FILES={"package-lock.json","yarn.lock","*.min.js","*.min.css"}

class CodeLoader(BaseLoader):
    supported_exts = set(LANG_MAP.keys())

    def _should_ignore(self, path: Path) -> bool:
        for part in path.parts:
            if part in IGNORE_DIRS:
                return True
        for pat in IGNORE_FILES:
            if fnmatch.fnmatch(path.name, pat):
                return True
        return False

    def load(self, path: Path):
        if self._should_ignore(path):
            return []
        if path.stat().st_size > 2_000_000:
            return []
        if path.stat().st_size == 0:
            return []
        try:
            # try utf-8, fallback
            try:
                text = path.read_text(encoding="utf-8")
            except:
                text = path.read_bytes().decode("utf-8", errors="ignore")
        except Exception as e:
            logger.debug(f"code read {path}: {e}")
            return []
        if not text.strip():
            return []
        # skip minified (avg line length > 500)
        lines=text.splitlines()
        if lines and sum(len(l) for l in lines)/max(len(lines),1) > 800:
            return []
        # truncate
        if len(text) > 500_000:
            text = text[:500_000] + "\n// truncated"
        lang = LANG_MAP.get(path.suffix.lower(), path.suffix.lstrip("."))
        # add header with imports context
        header_lines=[]
        for l in lines[:20]:
            if any(k in l for k in ("import ","from ","#include","require(")):
                header_lines.append(l.strip())
        header = f"// file: {path.name} | lang: {lang}"
        if header_lines:
            header += " | " + "; ".join(header_lines[:3])
        wrapped = f"{header}\n```{lang}\n{text}\n```"
        return [Document(content=wrapped, source=str(path), doc_type="code", title=path.name, metadata={"language": lang, "ext": path.suffix, "lines": len(lines), "header": header})]
