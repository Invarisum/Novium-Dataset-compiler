#!/usr/bin/env python3
"""
Skeleton Folder Watcher - refined: incremental, ignore patterns, debounced, logging
Drop files into 01_drop_here/ and auto-build to 03_dataset/; no CLI needed.
"""
import sys, time, json, pathlib, hashlib, logging, os, threading
logger = logging.getLogger("rag_engine.watch")
ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent if (ROOT.parent / "rag_engine").exists() else ROOT
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rag_engine.config import PipelineConfig
from rag_engine.pipeline import RAGPipeline
from rag_engine.engram.scheduler import run_cycle as sched_run_cycle
from rag_engine.utils.helpers import setup_logging

DROP = ROOT / "01_drop_here"
OUT = ROOT / "03_dataset"
STATE = ROOT / "02_processing" / ".watch_state.json"

POLL_SEC = 2
DEBOUNCE_SEC = 1.5

def file_fingerprint(p: pathlib.Path):
    try:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(81920), b""):
                h.update(chunk)
        return f"{p.stat().st_size}:{h.hexdigest()[:16]}"
    except: return ""

def collect_files():
    if not DROP.exists(): return []
    files = [p for p in DROP.rglob("*") if p.is_file() and p.name != ".gitkeep" and p.name != "links.txt" and not p.name.startswith(".")]
    # ignore files still being written (size changing)
    stable=[]
    for f in files:
        try:
            s1=f.stat().st_size; time.sleep(0.05); s2=f.stat().st_size
            if s1==s2 and s1>0: stable.append(f)
            elif s1==0: continue
            else: stable.append(f) # allow but will retry
        except: pass
    return stable

def read_links():
    links=[]
    for lf in [DROP/"links.txt"]:
        if lf.exists():
            try:
                txt = lf.read_text(encoding="utf-8", errors="ignore")
                for line in txt.splitlines():
                    line=line.strip()
                    if line and not line.startswith("#") and line.startswith("http"):
                        links.append(line)
            except: pass
    for p in DROP.rglob("*.url"):
        try: links.append(pathlib.Path(p).read_text(encoding="utf-8").strip())
        except: pass
    return list(dict.fromkeys(links))

def load_state():
    if STATE.exists():
        try: return json.loads(STATE.read_text(encoding="utf-8"))
        except: return {}
    return {}

def save_state(s):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=2), encoding="utf-8")

def build(force=False):
    files = collect_files()
    links = read_links()
    if not files and not links:
        return None
    state = load_state()
    fps = {str(p.resolve()): file_fingerprint(p) for p in files}
    if not force and fps == state.get("fingerprints") and links == state.get("links") and (OUT/"rag_dataset.jsonl").exists():
        logging.info("[watch] No change, skip")
        return None
    # also wait for files to settle
    time.sleep(0.5)
    print(f"\n[watch] Building from {len(files)} files + {len(links)} links...")
    cfg = PipelineConfig(
        input_paths=[DROP],
        url_list=links,
        output_dir=OUT,
        chunk_size=800, chunk_overlap=150, chunk_mode="recursive",
        embedding_model="tfidf",
        output_formats=["jsonl"],
        recursive=True, incremental=False, deduplicate=True, log_level="INFO"
    )
    pipe = RAGPipeline(cfg)
    try:
        res = pipe.run()
        if res:
            _, _, manifest = res
            state["fingerprints"]=fps; state["links"]=links; state["last_build"]=time.time()
            save_state(state)
            # auto-run the engram decay/RL cycle after each build so the memory
            # tier stays fresh (watch-loop scheduler)
            try:
                from rag_engine.engram.retriever import find_pack
                if find_pack(OUT):
                    rep = sched_run_cycle(OUT)
                    print(f"[watch] scheduler cycle: decayed={rep.get('decayed')} reinforced={rep.get('reinforced')}")
            except Exception as e:
                logger.debug(f"watch scheduler cycle skipped: {e}")
            print(f"[watch] Done -> {OUT.resolve()} | {manifest}")
        return res
    except Exception as e:
        import traceback; traceback.print_exc()
        return None

def try_watchdog():
    try:
        import watchdog
        return True
    except: return False

def poll_loop():
    setup_logging("INFO")
    print(f"[watch] Watching {DROP.resolve()} -> {OUT.resolve()}")
    print(f"       Drop videos, photos, pdfs, docx, pptx, xlsx, books, notes, code anywhere under 01_drop_here/")
    print(f"       Add URLs to 01_drop_here/links.txt | Polling every {POLL_SEC}s (pip install watchdog for instant) | Ctrl+C stop\n")
    last_change=0; last_sig=None
    while True:
        try:
            files=collect_files(); links=read_links()
            sig=(tuple(sorted(str(p) for p in files)), tuple(links))
            if sig != last_sig:
                last_sig=sig; last_change=time.time()
                print(f"[watch] Change detected: {len(files)} files {len(links)} links", end="\r")
            if last_change and time.time() - last_change > DEBOUNCE_SEC:
                last_change=0
                build()
            time.sleep(POLL_SEC)
        except KeyboardInterrupt:
            print("\n[watch] Stopped."); break

def watchdog_loop():
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    import time as t
    setup_logging("INFO")
    print(f"[watch] Watching (instant) {DROP.resolve()} -> {OUT.resolve()} (Ctrl+C stop)\n")
    class Handler(FileSystemEventHandler):
        def __init__(self):
            self.last=t.time()
            self.pending=set()
            self.lock=threading.Lock()
        def on_any_event(self, event):
            if event.is_directory: return
            if ".gitkeep" in event.src_path: return
            if event.src_path.endswith(".tmp"): return
            with self.lock:
                self.pending.add(event.src_path)
            now=t.time()
            if now - self.last < DEBOUNCE_SEC: return
            self.last=now
            # debounce + burst coalesce
            def delayed():
                t.sleep(DEBOUNCE_SEC)
                with self.lock:
                    pending=list(self.pending); self.pending.clear()
                # ensure all pending files settled
                for p_str in pending:
                    p=pathlib.Path(p_str)
                    if p.exists() and p.is_file():
                        try:
                            s1=p.stat().st_size; t.sleep(0.2); s2=p.stat().st_size
                            if s1!=s2:
                                with self.lock: self.pending.add(p_str)
                                return
                        except: pass
                build()
            threading.Thread(target=delayed, daemon=True).start()
    h=Handler(); obs=Observer(); obs.schedule(h, str(DROP), recursive=True); obs.start()
    build() # initial
    try:
        while True: t.sleep(1)
    except KeyboardInterrupt:
        obs.stop()
    obs.join()

if __name__ == "__main__":
    for d in ["videos","photos","documents","books","notes","code"]:
        (DROP/d).mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT/"02_processing").mkdir(parents=True, exist_ok=True)
    if try_watchdog():
        try: watchdog_loop()
        except: poll_loop()
    else:
        poll_loop()
