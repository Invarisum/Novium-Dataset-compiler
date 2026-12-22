#!/usr/bin/env python3
"""
Drop App - refined: file-type auto-routing, remove button, search, chunk-mode, validation
"""
import sys, pathlib, json, threading, re, logging
ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent if (ROOT.parent / "rag_engine").exists() else ROOT
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    BaseTk = TkinterDnD.Tk
    HAS_DND = True
except ImportError:
    BaseTk = tk.Tk
    HAS_DND = False

from rag_engine.config import PipelineConfig
from rag_engine.pipeline import RAGPipeline

DROP = ROOT / "01_drop_here"
OUT = ROOT / "03_dataset"

CATEGORIES = {
    "videos": {"exts": (".mp4",".mkv",".avi",".mov",".webm",".mp3",".wav",".m4a",".flac",".ogg"), "dir": DROP/"videos", "label": "🎬 Videos", "color":"#1a1d24"},
    "photos": {"exts": (".png",".jpg",".jpeg",".webp",".bmp",".tiff",".tif",".gif",".heic"), "dir": DROP/"photos", "label": "🖼️ Photos", "color":"#1a1d24"},
    "documents": {"exts": (".pdf",".docx",".doc",".pptx",".ppt",".xlsx",".xls",".csv"), "dir": DROP/"documents", "label": "📄 Documents", "color":"#1a1d24"},
    "books": {"exts": (".epub",".mobi",".azw"), "dir": DROP/"books", "label": "📚 Books", "color":"#1a1d24"},
    "notes": {"exts": (".txt",".md",".rst",".json",".yaml"), "dir": DROP/"notes", "label": "📝 Notes", "color":"#1a1d24"},
    "code": {"exts": (".py",".js",".ts",".jsx",".tsx",".java",".cpp",".c",".go",".rs",".html",".css",".sql",".php"), "dir": DROP/"code", "label": "💻 Code", "color":"#1a1d24"},
}

def auto_category(path: pathlib.Path) -> str:
    ext=path.suffix.lower()
    for k,info in CATEGORIES.items():
        if ext in info["exts"]: return k
    return "documents"

class DropApp:
    def __init__(self, root):
        self.root = root
        root.title("RAG Skeleton — Drop Zone v2")
        root.geometry("1020x760")
        root.configure(bg="#0f1115")
        self.staged = {k: [] for k in CATEGORIES}

        hdr = tk.Frame(root, bg="#0f1115")
        hdr.pack(fill="x", padx=16, pady=10)
        tk.Label(hdr, text="Drop Skeleton v2", font=("Segoe UI", 20, "bold"), bg="#0f1115", fg="white").pack(side="left")
        sub = "Drop anywhere → auto-routed by type → Builds to 03_dataset/"
        if not HAS_DND: sub += "  • pip install tkinterdnd2 for drag-and-drop"
        tk.Label(hdr, text=sub, bg="#0f1115", fg="#9aa0a6").pack(side="left", padx=16)

        grid = tk.Frame(root, bg="#0f1115")
        grid.pack(fill="both", expand=True, padx=12, pady=4)
        self.zone_widgets = {}
        for idx, (key, info) in enumerate(CATEGORIES.items()):
            r,c = divmod(idx, 3)
            card = tk.Frame(grid, bg=info["color"], bd=1, highlightbackground="#2a2e39", highlightthickness=1)
            card.grid(row=r, column=c, padx=8, pady=8, sticky="nsew")
            grid.grid_columnconfigure(c, weight=1); grid.grid_rowconfigure(r, weight=1)
            tk.Label(card, text=info["label"], font=("Segoe UI", 12, "bold"), bg=info["color"], fg="white").pack(pady=(10,2))
            tk.Label(card, text=", ".join(info["exts"][:5])+"…", font=("Segoe UI", 7), bg=info["color"], fg="#7a8089").pack()
            btn = tk.Button(card, text="Click to add  •  drag here", bg="#2a5bd7", fg="white", activebackground="#1e4bc0", relief="flat", padx=10, pady=5, command=lambda k=key: self.browse(k))
            btn.pack(pady=8, padx=10, fill="x")
            cnt = tk.Label(card, text="0 files", bg=info["color"], fg="#aab0b8", font=("Segoe UI", 9))
            cnt.pack()
            # list with scrollbar
            fr = tk.Frame(card, bg=info["color"])
            fr.pack(fill="both", padx=6, pady=6, expand=True)
            lst = tk.Listbox(fr, height=5, bg="#0f1115", fg="#d0d4da", selectmode="extended", font=("Consolas", 8), relief="flat", highlightthickness=0)
            sb = tk.Scrollbar(fr, command=lst.yview)
            lst.config(yscrollcommand=sb.set)
            lst.pack(side="left", fill="both", expand=True)
            sb.pack(side="right", fill="y")
            lst.bind("<Delete>", lambda e, k=key: self.remove_selected(k))
            self.zone_widgets[key] = (cnt, lst, card, btn)
            if HAS_DND:
                try:
                    for w in (card,lst,btn):
                        w.drop_target_register(DND_FILES)
                        w.dnd_bind('<<Drop>>', lambda e, k=key: self.on_drop(e, k))
                except: pass

        # urls + options
        opts = tk.Frame(root, bg="#0f1115")
        opts.pack(fill="x", padx=12, pady=6)
        tk.Label(opts, text="Links (one per line):", bg="#0f1115", fg="white").pack(anchor="w")
        self.url_text = tk.Text(opts, height=3, bg="#1a1d24", fg="white", insertbackground="white", font=("Consolas", 9))
        self.url_text.pack(fill="x", pady=4)
        lf = DROP/"links.txt"
        if lf.exists():
            self.url_text.insert("1.0", lf.read_text(encoding="utf-8", errors="ignore"))

        ctrl = tk.Frame(root, bg="#0f1115")
        ctrl.pack(fill="x", padx=12, pady=4)
        for label,var,vals, w in [("Chunk", tk.IntVar(value=800), None, 6), ("Overlap", tk.IntVar(value=150), None, 6)]:
            tk.Label(ctrl, text=label, bg="#0f1115", fg="white").pack(side="left")
            tk.Spinbox(ctrl, from_=100, to=3000, textvariable=var, width=w).pack(side="left", padx=6)
            if label=="Chunk": self.chunk_var=var
            else: self.overlap_var=var
        tk.Label(ctrl, text="Mode", bg="#0f1115", fg="white").pack(side="left", padx=(10,0))
        self.mode_var = tk.StringVar(value="recursive")
        ttk.Combobox(ctrl, textvariable=self.mode_var, values=["recursive","token","semantic"], width=10, state="readonly").pack(side="left", padx=6)
        tk.Label(ctrl, text="Embedding", bg="#0f1115", fg="white").pack(side="left", padx=(10,0))
        self.embed_var = tk.StringVar(value="tfidf")
        ttk.Combobox(ctrl, textvariable=self.embed_var, values=["tfidf","bge","minilm","sentence-transformers","openai","none"], width=14, state="readonly").pack(side="left", padx=6)
        tk.Label(ctrl, text="Output", bg="#0f1115", fg="white").pack(side="left", padx=(10,0))
        self.fmt_var = tk.StringVar(value="jsonl")
        ttk.Combobox(ctrl, textvariable=self.fmt_var, values=["jsonl","json","csv","md","engram"], width=8, state="readonly").pack(side="left", padx=6)
        tk.Button(ctrl, text="Save as…", bg="#2a2e39", fg="white", relief="flat", command=self.choose_output).pack(side="left", padx=6)
        self.output_file_var = tk.StringVar(value=str(OUT / "rag_dataset.jsonl"))
        tk.Label(ctrl, textvariable=self.output_file_var, bg="#0f1115", fg="#7a8089", font=("Segoe UI", 7)).pack(side="left", padx=6)
        self.dedup_var = tk.BooleanVar(value=True)
        tk.Checkbutton(ctrl, text="Dedup", variable=self.dedup_var, bg="#0f1115", fg="white", selectcolor="#1a1d24").pack(side="left", padx=6)
        self.incr_var = tk.BooleanVar(value=True)
        tk.Checkbutton(ctrl, text="Incremental", variable=self.incr_var, bg="#0f1115", fg="white", selectcolor="#1a1d24").pack(side="left")
        # C++ badge
        try:
            import rag_engine_cpp
            cpp_txt = f"C++ {rag_engine_cpp.version()} threads={rag_engine_cpp.threads()}"
            cpp_col = "#00b887"
        except:
            cpp_txt = "Python fallback"
            cpp_col = "#7a8089"
        tk.Label(ctrl, text=cpp_txt, bg="#0f1115", fg=cpp_col, font=("Segoe UI", 8, "bold")).pack(side="right")

        self.progress = ttk.Progressbar(root, mode="indeterminate")
        self.status = tk.Label(root, text="Ready. Drop files then Build.", bg="#0f1115", fg="#9aa0a6", font=("Segoe UI", 9))
        self.status.pack(fill="x", padx=12)

        bar = tk.Frame(root, bg="#0f1115")
        bar.pack(fill="x", padx=12, pady=8)
        tk.Button(bar, text="Remove selected (Del)", bg="#3a2a2a", fg="white", relief="flat", command=self.remove_selected_all).pack(side="left")
        tk.Button(bar, text="Clear all", bg="#2a2e39", fg="white", relief="flat", command=self.clear).pack(side="left", padx=6)
        tk.Button(bar, text="Open dataset", bg="#2a2e39", fg="white", relief="flat", command=self.open_out).pack(side="left")
        tk.Button(bar, text="Search", bg="#2a2e39", fg="white", relief="flat", command=self.search_window).pack(side="left", padx=6)
        tk.Button(bar, text="🧠 Brain", bg="#2a2e39", fg="white", relief="flat", command=self.brain_window).pack(side="left")
        tk.Button(bar, text="⏳ Decay cycle", bg="#2a2e39", fg="white", relief="flat", command=self.decay_cycle).pack(side="left", padx=6)
        self.build_btn = tk.Button(bar, text="🚀 BUILD DATASET", bg="#00b887", fg="white", font=("Segoe UI", 11, "bold"), relief="flat", padx=18, pady=6, command=self.build)
        self.build_btn.pack(side="right")
        self.preview = tk.Text(root, height=9, bg="#0b0d10", fg="#c9d1d9", font=("Consolas", 8))
        self.preview.pack(fill="both", padx=12, pady=(0,12))
        # also allow dropping on root
        if HAS_DND:
            try:
                root.drop_target_register(DND_FILES)
                root.dnd_bind('<<Drop>>', lambda e: self.on_drop(e, "auto"))
            except: pass

    def browse(self, key):
        paths = filedialog.askopenfilenames(title=f"Add {key}", filetypes=[("All","*.*")])
        for p in paths:
            self.stage_file(pathlib.Path(p), key)

    def on_drop(self, event, key):
        data=event.data
        files=re.findall(r'\{([^}]+)\}|(\S+)', data)
        for a,b in files:
            p=pathlib.Path(a or b)
            if p.is_file():
                target = key if key!="auto" else auto_category(p)
                self.stage_file(p, target)
            elif p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file():
                        target = auto_category(f) if key=="auto" else key
                        self.stage_file(f, target)

    def stage_file(self, path: pathlib.Path, key: str):
        if key not in CATEGORIES: key=auto_category(path)
        info=CATEGORIES[key]
        # avoid dup list
        if str(path) in self.staged[key]:
            return
        self.staged[key].append(str(path))
        cnt,lst,_,_=self.zone_widgets[key]
        lst.insert("end", path.name)
        cnt.config(text=f"{lst.size()} files")
        # copy to drop
        try:
            import shutil
            dest_dir=info["dir"]; dest_dir.mkdir(parents=True, exist_ok=True)
            dest=dest_dir/path.name
            if not dest.exists() or dest.stat().st_size != path.stat().st_size:
                shutil.copy2(str(path), str(dest))
        except Exception as e:
            print(f"copy {path}: {e}")
        self.status.config(text=f"Staged {path.name} → {key}")

    def remove_selected(self, key=None):
        # remove from specific key listbox
        for k,(cnt,lst,_,_) in self.zone_widgets.items():
            if key and k!=key: continue
            sel=list(lst.curselection())
            for idx in reversed(sel):
                name=lst.get(idx)
                lst.delete(idx)
                # also try remove file from staged and disk drop
                # find staged entry with same name
                self.staged[k]=[p for p in self.staged[k] if pathlib.Path(p).name != name]
                try:
                    fp=CATEGORIES[k]["dir"]/name
                    if fp.exists(): fp.unlink()
                except: pass
            cnt.config(text=f"{lst.size()} files")

    def remove_selected_all(self):
        self.remove_selected(None)

    def choose_output(self):
        fmt = self.fmt_var.get()
        ext_map={"jsonl":".jsonl","json":".json","csv":".csv","md":".md","engram":".jsonl"}
        ext = ext_map.get(fmt, ".jsonl")
        default_name = "engram_pack.jsonl" if fmt=="engram" else f"rag_dataset{ext}"
        path = filedialog.asksaveasfilename(title="Save as", defaultextension=ext, filetypes=[(fmt.upper(), f"*{ext}"), ("All","*.*")], initialfile=default_name)
        if path:
            self.output_file_var.set(path)
            self.status.config(text=f"Output -> {path}")

    def clear(self):
        for k,(cnt,lst,_,_) in self.zone_widgets.items():
            lst.delete(0,"end"); cnt.config(text="0 files"); self.staged[k]=[]
        self.status.config(text="Cleared.")

    def open_out(self):
        import os, subprocess, platform
        OUT.mkdir(parents=True, exist_ok=True)
        p=str(OUT.resolve())
        try:
            if platform.system()=="Windows": os.startfile(p)
            elif platform.system()=="Darwin": subprocess.Popen(["open", p])
            else: subprocess.Popen(["xdg-open", p])
        except: messagebox.showinfo("Output", p)

    def search_window(self):
        from rag_engine.engram.retriever import find_pack
        pack=find_pack(OUT); jp=OUT/"rag_dataset.jsonl"
        if pack.exists(): mode="engram"
        elif jp.exists(): mode="hybrid"
        else:
            messagebox.showwarning("No dataset", "Build first"); return
        title={"engram":"Engram recall","hybrid":"Hybrid search"}[mode]
        win=tk.Toplevel(self.root); win.title(title); win.geometry("760x520")
        tk.Label(win, text=f"Query ({mode})").pack(anchor="w", padx=8, pady=4)
        qvar=tk.StringVar()
        ent=tk.Entry(win, textvariable=qvar, font=("Segoe UI",10)); ent.pack(fill="x", padx=8); ent.focus_set()
        txt=tk.Text(win, font=("Consolas",9), bg="#0b0d10", fg="#c9d1d9"); txt.pack(fill="both", expand=True, padx=8, pady=8)
        def do_search(*_):
            q=qvar.get().strip()
            if not q: return
            txt.delete("1.0","end")
            try:
                if mode=="engram":
                    from rag_engine.engram.retriever import EngramRetriever
                    r=EngramRetriever(pack)
                    hits=r.recall(q, k=8)  # touch=True: searching rewards memories (RL)
                    r.save()               # persist access + reward signal for the scheduler
                    if not hits: txt.insert("end","No recall")
                    for h in hits:
                        e=h["engram"]
                        src=e["sources"][0]["title"] if e["sources"] else "?"
                        kw=", ".join(e.get("keywords",[])[:6])
                        txt.insert("end", f"[{h['activation']:.3f}] {e['type']} imp={e['importance']:.2f} str={e['strength']:.2f} :: {src}\n  kw: {kw}\n{e['text'][:600]}\n---\n")
                else:
                    from rag_engine.retrieval.hybrid import HybridSearcher
                    hs=HybridSearcher.from_jsonl(jp)
                    hits=hs.search(q, k=8)
                    if not hits: txt.insert("end","No hits")
                    for h in hits:
                        txt.insert("end", f"[{h['score']:.3f}] bm25={h['bm25']} vec={h['vector_sim']} {h.get('title','?')} ({h.get('doc_type','?')})\n{h['text'][:600]}\n---\n")
            except Exception as e:
                txt.insert("end", f"error: {e}")
        tk.Button(win, text="Search (Enter)", command=do_search).pack(pady=4)
        ent.bind("<Return>", do_search)

    def _preview_engram(self, pack_p: pathlib.Path, brain_p: pathlib.Path, manifest: dict):
        self.preview.delete("1.0","end")
        try:
            b=json.loads(brain_p.read_text(encoding="utf-8")) if brain_p.exists() else {}
            st=b.get("stats",{})
            self.preview.insert("end",
                f"engrams: {st.get('engrams','?')} {st.get('by_type',{})}\n"
                f"associations: {st.get('associations','?')}  consolidated groups: {st.get('consolidated_groups','?')}\n"
                f"concepts: {len(b.get('concepts',[]))}  topics: {len(b.get('topics',[]))}\n\n")
            for c in b.get("concepts",[])[:12]:
                self.preview.insert("end", f"  • {c['name']} ×{c['mentions']} ({c['kind']})\n")
            if b.get("topics"):
                self.preview.insert("end", "\ntopics:\n")
                for t in b.get("topics",[])[:6]:
                    self.preview.insert("end", f"  #{t['size']} {', '.join(t['keywords'][:5])}\n")
        except Exception as e:
            self.preview.insert("end", f"(brain preview failed: {e})\n")

    def brain_window(self):
        bp=OUT/"brain.json"
        if not bp.exists():
            messagebox.showwarning("No brain", "Build with Output = engram first"); return
        win=tk.Toplevel(self.root); win.title("Brain — concept graph"); win.geometry("860x560")
        txt=tk.Text(win, font=("Consolas",9), bg="#0b0d10", fg="#c9d1d9"); txt.pack(fill="both", expand=True, padx=8, pady=8)
        try:
            b=json.loads(bp.read_text(encoding="utf-8"))
            st=b.get("stats",{})
            txt.insert("end", f"🧠 BRAIN — built {b.get('built_at','?')}\n")
            txt.insert("end", f"engrams {st.get('engrams')} | by_type {st.get('by_type')} | associations {st.get('associations')} | consolidated {st.get('consolidated_groups')}\n")
            txt.insert("end", "="*70+"\n\nCONCEPTS (shared entities/topics)\n")
            for c in b.get("concepts",[])[:40]:
                txt.insert("end", f"  {c['name']:<30} ×{c['mentions']:<4} imp={c['importance']:.2f} ({c['kind']})\n")
            txt.insert("end", "\nEDGES (co-occurrence, top)\n")
            for e in b.get("edges",[])[:20]:
                txt.insert("end", f"  {e['a']} <-> {e['b']} (w={e['weight']})\n")
            txt.insert("end", "\nTOPICS\n")
            for t in b.get("topics",[])[:15]:
                txt.insert("end", f"  [{t['size']}] {', '.join(t['keywords'][:6])}\n      {t['summary'][:90]}\n")
            if b.get("timeline"):
                txt.insert("end", "\nTIMELINE\n")
                for m,n in b.get("timeline",[]):
                    txt.insert("end", f"  {m}: {'█'*min(n,40)} {n}\n")
        except Exception as e:
            txt.insert("end", f"failed to read brain.json: {e}")

    def decay_cycle(self):
        from rag_engine.engram.retriever import find_pack
        pack=find_pack(OUT)
        if not pack.exists():
            messagebox.showwarning("No engram pack", "Build with Output = engram first"); return
        self.status.config(text="Decay + reinforcement cycle…")
        def worker():
            try:
                from rag_engine.engram.scheduler import run_cycle
                rep=run_cycle(pack)
                def done():
                    self.preview.delete("1.0","end")
                    self.preview.insert("end", json.dumps(rep, indent=2)[:2500])
                    self.status.config(text=f"Cycle: {rep['decayed']} decayed, {rep['reinforced']} reinforced, {rep['engrams']} engrams")
                self.root.after(0,done)
            except Exception as e:
                def err(): self.status.config(text=f"Cycle failed: {e}")
                self.root.after(0,err)
        threading.Thread(target=worker, daemon=True).start()

    def build(self):
        urls=[l.strip() for l in self.url_text.get("1.0","end").splitlines() if l.strip() and not l.strip().startswith("#") and l.strip().startswith("http")]
        try: (DROP/"links.txt").write_text("\n".join(urls), encoding="utf-8")
        except: pass
        self.build_btn.config(state="disabled")
        self.progress.pack(fill="x", padx=12, pady=4); self.progress.start(12)
        self.status.config(text="Building…")
        def worker():
            try:
                fmt = self.fmt_var.get()
                # output file handling
                out_file = pathlib.Path(self.output_file_var.get()) if self.output_file_var.get() else None
                if fmt == "engram":
                    # engram builds pack+brain into a directory; only honor an explicit Save as… location
                    if out_file and out_file.name in ("rag_dataset.jsonl", "engram_pack.jsonl"):
                        out_file = None  # untouched default -> build into 03_dataset/
                    out_dir = out_file.parent if out_file else OUT
                    cfg=PipelineConfig(
                        input_paths=[DROP], url_list=urls, output_dir=out_dir,
                        chunk_size=int(self.chunk_var.get()), chunk_overlap=int(self.overlap_var.get()), chunk_mode=self.mode_var.get(),
                        embedding_model=self.embed_var.get(), output_formats=["engram"], output_file=None, deduplicate=self.dedup_var.get(), incremental=self.incr_var.get(), log_level="INFO"
                    )
                else:
                    # ensure fmt matches chosen file
                    if out_file and out_file.suffix.lower() != f".{fmt}":
                        fmt = out_file.suffix.lower().lstrip(".")
                    out_dir = out_file.parent if out_file else OUT
                    cfg=PipelineConfig(
                        input_paths=[DROP], url_list=urls, output_dir=out_dir,
                        chunk_size=int(self.chunk_var.get()), chunk_overlap=int(self.overlap_var.get()), chunk_mode=self.mode_var.get(),
                        embedding_model=self.embed_var.get(), output_formats=[fmt], output_file=out_file, deduplicate=self.dedup_var.get(), incremental=self.incr_var.get(), log_level="INFO"
                    )
                pipe=RAGPipeline(cfg)
                res=pipe.run()
                def done():
                    self.progress.stop(); self.progress.pack_forget(); self.build_btn.config(state="normal")
                    if res:
                        _,_,manifest=res
                        out_file = pathlib.Path(self.output_file_var.get()) if self.output_file_var.get() else None
                        if self.fmt_var.get() == "engram" or (out_file is None and manifest.get("engrams")):
                            from rag_engine.engram.retriever import find_pack
                            pack_p = find_pack(out_file.parent if out_file else OUT)
                            brain_p = pack_p.parent / "brain.json" if pack_p else None
                            self.status.config(text=f"Done: {manifest.get('engrams','?')} engrams → {pack_p.name} + brain.json")
                            self._preview_engram(pack_p, brain_p, manifest)
                            messagebox.showinfo("Engram built", f"{manifest.get('engrams','?')} engrams\n\n{pack_p}\n{brain_p}")
                            return
                        if out_file is None:
                            out_file = OUT / {"jsonl":"rag_dataset.jsonl","json":"rag_dataset.json","csv":"rag_dataset.csv","md":"rag_dataset.md"}.get(self.fmt_var.get(), f"rag_dataset.{self.fmt_var.get()}")
                        self.status.config(text=f"Done: {manifest['chunks']} chunks → {out_file}")
                        # per-file progress + error toast
                        errs = OUT / "errors.json" if OUT.exists() else pathlib.Path(".") / "errors.json"
                        # check actual output dir
                        err_path = (out_file.parent / "errors.json") if out_file else OUT / "errors.json"
                        err_msg=""
                        if err_path.exists():
                            try:
                                errs_data=json.loads(err_path.read_text(encoding="utf-8"))
                                if errs_data:
                                    err_msg=f"\n{len(errs_data)} files had warnings (see errors.json)"
                            except: pass
                        if out_file.exists():
                            txt = out_file.read_text(encoding="utf-8", errors="ignore")[:2000]
                            self.preview.delete("1.0","end")
                            self.preview.insert("end", txt[:2000] + err_msg)
                        messagebox.showinfo("Done", f"{manifest}{err_msg}\n\n{out_file}")
                    else:
                        self.status.config(text="No files - drop something first")
                        messagebox.showwarning("Empty","No files in 01_drop_here/")
                self.root.after(0,done)
            except Exception as e:
                import traceback; traceback.print_exc()
                def err():
                    self.progress.stop(); self.progress.pack_forget(); self.build_btn.config(state="normal")
                    self.status.config(text=f"Error: {e}"); messagebox.showerror("Build failed", str(e))
                self.root.after(0,err)
        threading.Thread(target=worker, daemon=True).start()

if __name__ == "__main__":
    for info in CATEGORIES.values():
        info["dir"].mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    app=BaseTk()
    try: app.tk.call('tk','scaling',1.2)
    except: pass
    DropApp(app)
    app.mainloop()
