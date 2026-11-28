import hashlib, re, pathlib, logging, json, os, time
from typing import Any

logger = logging.getLogger("rag_engine")

# --- C++ acceleration (optional) ---
_HAS_CPP = False
_cpp = None
try:
    import rag_engine_cpp as _cpp
    _HAS_CPP = True
    logger.debug(f"C++ engine { _cpp.version()} loaded")
except ImportError:
    try:
        import importlib.util, pathlib as _pl
        spec = importlib.util.find_spec("rag_engine_cpp")
        if spec is None:
            # try local file
            import sys
            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
            import rag_engine_cpp as _cpp
            _HAS_CPP = True
    except: _HAS_CPP = False

def file_hash(path: pathlib.Path, n_bytes: int = 8192) -> str:
    if _HAS_CPP:
        try: return _cpp.file_hash(str(path))
        except: pass
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while chunk := f.read(n_bytes):
                h.update(chunk)
    except Exception:
        return hashlib.sha256(str(path).encode()).hexdigest()[:16]
    return h.hexdigest()[:16]

def content_hash(text: str) -> str:
    if _HAS_CPP:
        try: return _cpp.content_hash(text)
        except: pass
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]

def clean_text(t: str) -> str:
    if not t:
        return ""
    if _HAS_CPP:
        try:
            cpp_res = _cpp.clean_text(t)
            # C++ already does control strip + collapse, but add smart quotes
            cpp_res = cpp_res.replace("“","\"").replace("”","\"").replace("’","'").replace("—","-")
            return cpp_res
        except: pass
    t = t.replace("\r", "\n")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" +\n", "\n", t)
    t = t.replace("“","\"").replace("”","\"").replace("’","'").replace("—","-")
    return t.strip()

def truncate(s: str, n: int = 200) -> str:
    return s if len(s) <= n else s[:n] + "…"

def safe_filename(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]", "_", s)[:120]

def setup_logging(level: str = "INFO"):
    lvl = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(level=lvl, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    return logging.getLogger("rag_engine")

def is_hidden_path(p: pathlib.Path, workspace_name: str = "..... to dataset") -> bool:
    if p.name.startswith(".") and p.name not in (".",".."):
        return True
    for part in p.parts:
        if part == workspace_name:
            continue
        if part.startswith(".") and len(part)>1 and part[1].isalnum():
            return True
    return False

def load_ignore_patterns(root: pathlib.Path) -> list[str]:
    pats=[]
    for fn in [".ragignore", ".gitignore"]:
        fp = root / fn
        if fp.exists():
            try:
                for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line=line.strip()
                    if line and not line.startswith("#"):
                        pats.append(line)
            except: pass
    pats += ["__pycache__", "*.pyc", ".git", ".venv", "node_modules", ".DS_Store"]
    return pats

def should_ignore(path: pathlib.Path, patterns: list[str], root: pathlib.Path) -> bool:
    try:
        rel = str(path.relative_to(root)).replace("\\","/")
    except:
        rel = str(path).replace("\\","/")
    import fnmatch
    for pat in patterns:
        if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(path.name, pat) or pat in rel:
            return True
    return False

def estimate_tokens(text: str) -> int:
    if _HAS_CPP:
        try: return _cpp.estimate_tokens(text)
        except: pass
    return max(1, len(text)//4)

def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def cpp_available() -> bool:
    return _HAS_CPP

def chunk_with_cpp(text: str, chunk_size: int, overlap: int):
    if _HAS_CPP:
        try: return _cpp.chunk_recursive(text, chunk_size, overlap)
        except: pass
    return None

def chunk_token_cpp(text: str, chunk_size: int, overlap: int):
    if _HAS_CPP:
        try: return _cpp.chunk_token(text, chunk_size, overlap)
        except: pass
    return None

def batch_file_hash_cpp(paths: list[pathlib.Path]) -> dict:
    if _HAS_CPP:
        try:
            res = _cpp.batch_file_hash([str(p) for p in paths])
            return {pathlib.Path(k): v for k,v in res.items()}
        except: pass
    return {p: file_hash(p) for p in paths}
