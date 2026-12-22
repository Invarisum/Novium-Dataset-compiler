#!/usr/bin/env python3
"""
Web Drop - refined: streaming upload, progress, search, chunk options, file list
"""
import sys, pathlib, json, re, shutil, tempfile, types, threading, webbrowser, urllib.parse, mimetypes, logging, os, secrets, html
ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent if (ROOT.parent / "rag_engine").exists() else ROOT
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from http.server import HTTPServer, BaseHTTPRequestHandler
DROP = ROOT / "01_drop_here"
OUT = ROOT / "03_dataset"
# Security: token auth (fail-closed; auto-generated unless pinned via env), upload cap,
# strict Host allowlist (DNS-rebinding defense). Bind stays 127.0.0.1.
TOKEN = os.environ.get("NOVIUM_WEB_TOKEN") or secrets.token_urlsafe(16)
MAX_UPLOAD_MB = float(os.environ.get("NOVIUM_WEB_MAX_MB", "200"))
ALLOWED_HOSTS = {"127.0.0.1:8000", "localhost:8000"}

HTML = r"""<!doctype html>
<meta charset="utf-8">
<title>RAG Skeleton — Web Drop v2</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,system-ui;background:#0f1115;color:#e6e8eb}
header{padding:16px 20px;border-bottom:1px solid #1f2430;display:flex;align-items:center;gap:12px;flex-wrap:wrap}
h1{margin:0;font-size:20px} .sub{color:#9aa0a6;font-size:12px}
.drop{margin:16px;border:2px dashed #2a5bd7;border-radius:14px;background:#171a22;padding:28px;text-align:center;transition:.15s}
.drop.drag{border-color:#00b887;background:#14201c}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:12px 16px}
.card{background:#1a1d24;border:1px solid #242a38;border-radius:10px;padding:10px;text-align:center;font-size:13px}
.card b{display:block;margin-bottom:4px}
.controls{margin:0 16px;display:flex;gap:10px;flex-wrap:wrap;align-items:end}
.controls label{font-size:12px;color:#c0c6d0}
input,select,textarea,button{border-radius:8px;border:1px solid #2a2e39;background:#0f1115;color:#fff;padding:6px 8px}
button.primary{background:#00b887;border-color:#00b887;color:#fff;font-weight:700;cursor:pointer}
button.primary:disabled{opacity:.5}
pre{background:#0b0d10;border:1px solid #1f2430;border-radius:8px;padding:10px;overflow:auto;max-height:300px;font-size:12px}
.badge{display:inline-block;background:#1f2430;border-radius:999px;padding:2px 8px;font-size:11px;color:#aab0b8}
.filelist{margin:8px 16px;display:flex;gap:6px;flex-wrap:wrap}
.filelist span{background:#1a1d24;border:1px solid #242a38;border-radius:999px;padding:4px 8px;font-size:11px}
</style>
<header>
 <h1>📦 Web Drop v2</h1>
 <span class="sub">Drop videos/photos/docs/books/notes/code anywhere → 03_dataset/</span>
 <span style="margin-left:auto"><a href="/dataset" style="color:#6ea8fe">Dataset</a> · <a href="/brain" style="color:#c792ea">🧠 Brain</a> · <a href="/search" style="color:#6ea8fe">Search</a></span>
</header>
<div id="drop" class="drop">
 <div style="font-size:16px">⬇️ Drag & drop files or folders here</div>
 <div style="color:#9aa0a6;margin:6px 0;font-size:13px">Videos, photos, PDFs, DOCX, PPTX, XLSX, EPUB, MD, PY… + links below</div>
 <input id="file" type="file" multiple webkitdirectory style="display:none">
 <input id="file2" type="file" multiple style="display:none">
 <button onclick="document.getElementById('file2').click()">Browse files</button>
 <button onclick="document.getElementById('file').click()">Browse folder</button>
 <div id="list" class="filelist"></div>
 <div id="up" style="color:#00b887;font-size:12px"></div>
</div>
<div class="controls">
 <label>Links<textarea id="urls" rows=3 style="width:300px" placeholder="https://..."></textarea></label>
 <label>Chunk<input id="cs" type="number" value="800" style="width:80px"></label>
 <label>Overlap<input id="ov" type="number" value="150" style="width:70px"></label>
 <label>Mode<select id="mode"><option>recursive</option><option>token</option><option>semantic</option></select></label>
 <label>Embedding<select id="emb"><option>tfidf</option><option>bge</option><option>minilm</option><option>sentence-transformers</option><option>openai</option><option>none</option></select></label>
 <label>Output<select id="fmt"><option>jsonl</option><option>json</option><option>csv</option><option>md</option><option>engram</option></select></label>
 <button id="build" class="primary" onclick="build()">🚀 Build</button>
 <span id="status" class="badge">Ready</span>
</div>
<div class="grid">
 <div class="card"><b>🎬 Videos</b>.mp4 .mkv .mp3 .wav</div>
 <div class="card"><b>🖼️ Photos</b>.jpg .png .webp + OCR</div>
 <div class="card"><b>📄 Documents</b>.pdf .docx .pptx .xlsx</div>
 <div class="card"><b>📚 Books</b>.epub</div>
 <div class="card"><b>📝 Notes</b>.md .txt .json</div>
 <div class="card"><b>💻 Code</b>.py .js .ts → dedup + code-aware</div>
</div>
<div style="margin:12px 16px">
 <h3 style="margin:6px 0">Preview <span id="cnt" class="badge"></span></h3>
 <pre id="preview">No build yet. Drop files & hit Build.</pre>
</div>
<script>
const TOK="__NOVIUM_TOKEN__";
const drop=document.getElementById('drop'), f1=document.getElementById('file'), f2=document.getElementById('file2'), list=document.getElementById('list'), up=document.getElementById('up'), status=document.getElementById('status'), preview=document.getElementById('preview'), cnt=document.getElementById('cnt');
let staged=[];
function addFiles(fs){ for(let f of fs) staged.push(f); render(); upload(staged.slice(-fs.length)); }
function render(){ list.innerHTML=staged.map(f=>`<span>${f.name}</span>`).join(''); cnt.textContent=staged.length+' files'; }
drop.addEventListener('dragover', e=>{e.preventDefault(); drop.classList.add('drag')});
drop.addEventListener('dragleave', ()=>drop.classList.remove('drag'));
drop.addEventListener('drop', e=>{e.preventDefault(); drop.classList.remove('drag'); addFiles(e.dataTransfer.files)});
f1.addEventListener('change', ()=>addFiles(f1.files));
f2.addEventListener('change', ()=>addFiles(f2.files));
async function upload(files){
 up.textContent='Uploading '+files.length+'…';
 let fd=new FormData(); for(let f of files) fd.append('files', f);
 let r=await fetch('/upload', {method:'POST', body:fd, headers:{'X-Novium-Token':TOK}}); let j=await r.json(); status.textContent=j.msg; up.textContent='';
}
async function build(){
 let btn=document.getElementById('build'); btn.disabled=true; status.textContent='Building…';
 let body={urls:document.getElementById('urls').value, chunk_size:+document.getElementById('cs').value, overlap:+document.getElementById('ov').value, mode:document.getElementById('mode').value, embedding:document.getElementById('emb').value, fmt:document.getElementById('fmt').value};
 let r=await fetch('/build', {method:'POST', headers:{'Content-Type':'application/json','X-Novium-Token':TOK}, body:JSON.stringify(body)});
 let j=await r.json(); status.textContent=j.msg||'Done'; preview.textContent=JSON.stringify(j, null, 2); btn.disabled=false;
}
</script>
"""

def parse_multipart(handler):
    """Streaming multipart/form-data parser — replaces cgi.FieldStorage
    (the cgi module was removed in Python 3.13). Streams each part to a
    temp file so large uploads never hit RAM.
    """
    ctype = handler.headers.get("Content-Type", "")
    m = re.search(r'boundary="?([^";]+)"?', ctype)
    if not m:
        return []
    delim = ("--" + m.group(1)).encode()
    end_delim = delim + b"--"
    rfile = handler.rfile
    items = []
    # advance to the first boundary
    line = rfile.readline()
    while line and line.rstrip(b"\r\n") != delim:
        line = rfile.readline()
    while line:
        # part headers
        disp = ""
        while True:
            line = rfile.readline()
            if not line or line in (b"\r\n", b"\n"):
                break
            k, _, v = line.decode("utf-8", "ignore").partition(":")
            if k.strip().lower() == "content-disposition":
                disp = v.strip()
        m_name = re.search(r'name="([^"]*)"', disp)
        m_file = re.search(r'filename="([^"]*)"', disp)
        filename = m_file.group(1) if m_file else None
        name = m_name.group(1) if m_name else (filename or "")
        # stream part body until the next boundary
        tmp = tempfile.TemporaryFile()
        term = False
        while True:
            line = rfile.readline()
            if not line:
                term = True
                break
            s = line.rstrip(b"\r\n")
            if s == delim or s == end_delim:
                term = (s == end_delim)
                break
            tmp.write(line)
        # the CRLF right before a boundary belongs to the delimiter
        pos = tmp.tell()
        if pos >= 2:
            tmp.truncate(pos - 2)
        tmp.seek(0)
        items.append(types.SimpleNamespace(name=name, filename=filename, file=tmp))
        if term:
            break
    return items

class Handler(BaseHTTPRequestHandler):
    def _authorized(self):
        if self.headers.get("X-Novium-Token") == TOKEN:
            return True
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if q.get("token", [""])[0] == TOKEN:
            return True
        return f"novium_token={TOKEN}" in (self.headers.get("Cookie") or "")

    def _guard(self):
        """Host allowlist (DNS-rebinding defense) + token auth (unauth/CSRF defense)."""
        if self.headers.get("Host", "") not in ALLOWED_HOSTS:
            self.send_error(403, "bad host"); return False
        if self._authorized():
            return True
        self.send_response(401); self.send_header("Content-Type","application/json"); self.end_headers()
        self.wfile.write(json.dumps({"error": "unauthorized: pass X-Novium-Token header or ?token= (printed at server start)"}).encode())
        return False

    def send_response(self, code, message=None):
        super().send_response(code, message)
        # Security headers on every response (DAST MED/LOW: missing headers)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")

    def _safe_out(self, name):
        """Resolve a user-supplied name under OUT; None if it escapes (path traversal)."""
        base = OUT.resolve()
        p = (base / name).resolve()
        try:
            p.relative_to(base)
        except ValueError:
            return None
        return p

    def do_GET(self):
        if not self._guard():
            return
        route = urllib.parse.urlparse(self.path).path
        if route in ("/","/index.html"):
            self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8")
            if "token=" in self.path:
                self.send_header("Set-Cookie", f"novium_token={TOKEN}; Path=/; SameSite=Strict")
            self.end_headers()
            self.wfile.write(HTML.replace("__NOVIUM_TOKEN__", TOKEN).encode())
        elif self.path.startswith("/dataset"):
            OUT.mkdir(parents=True, exist_ok=True)
            files = list(OUT.glob("*"))
            page = "<h2>03_dataset/</h2><ul>" + "".join(f'<li><a href="/file?name={urllib.parse.quote(f.name)}">{f.name}</a> ({f.stat().st_size} bytes) - <a href="/view?name={urllib.parse.quote(f.name)}">view</a></li>' for f in files) + "</ul><a href='/'>back</a>"
            self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8"); self.end_headers()
            self.wfile.write(page.encode())
        elif self.path.startswith("/view"):
            q=urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            name=q.get("name",[""])[0]
            p=self._safe_out(name)
            if p is not None and p.exists():
                txt=html.escape(p.read_text(encoding="utf-8", errors="ignore")[:20000])
                self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8"); self.end_headers()
                self.wfile.write(f"<pre>{txt}</pre><a href='/dataset'>back</a>".encode())
            else: self.send_error(404)
        elif self.path.startswith("/file"):
            q=urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            name=q.get("name",[""])[0]
            p=self._safe_out(name)
            if p is not None and p.exists() and p.is_file():
                safe_name=re.sub(r"[^A-Za-z0-9._-]", "_", name)
                self.send_response(200); self.send_header("Content-Type","application/octet-stream"); self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"'); self.end_headers()
                self.wfile.write(p.read_bytes())
            else: self.send_error(404)
        elif self.path.startswith("/brain"):
            bp=OUT/"brain.json"
            if not bp.exists():
                self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8"); self.end_headers()
                self.wfile.write(b"<h2>No brain yet</h2><p>Build with Output = engram first.</p><a href='/'>back</a>")
                return
            b=json.loads(bp.read_text(encoding="utf-8")); st=b.get("stats",{})
            def esc(s): return urllib.parse.quote(str(s))  # unused safeguard
            concepts="".join(f"<tr><td>{c['name']}</td><td>×{c['mentions']}</td><td>{c['importance']:.2f}</td><td>{c['kind']}</td></tr>" for c in b.get("concepts",[])[:60]) or "<tr><td colspan=4>none</td></tr>"
            topics="".join(f"<div class='card'><b>#{t['size']} {', '.join(t['keywords'][:4])}</b>{t['summary'][:80]}</div>" for t in b.get("topics",[])[:12]) or "<p>none</p>"
            timeline="".join(f"<span class='badge'>{m}: {n}</span> " for m,n in b.get("timeline",[])) or "<span class='badge'>no timeline</span>"
            edges="".join(f"<li>{e['a']} ↔ {e['b']} <span class='badge'>w={e['weight']}</span></li>" for e in b.get("edges",[])[:25]) or "<li>none</li>"
            page=f"""<!doctype html><meta charset=utf-8><title>Brain</title>
<style>body{{margin:0;font-family:Segoe UI,system-ui;background:#0f1115;color:#e6e8eb;padding:20px}}
h2{{margin:8px 0}} table{{border-collapse:collapse;width:100%;max-width:700px}} td,th{{border:1px solid #242a38;padding:5px 8px;font-size:13px}}
th{{background:#1a1d24;text-align:left}} .badge{{background:#1f2430;border-radius:999px;padding:2px 8px;font-size:11px;color:#aab0b8}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0;max-width:900px}}
.card{{background:#1a1d24;border:1px solid #242a38;border-radius:10px;padding:10px;font-size:12px}} a{{color:#6ea8fe}}</style>
<h2>🧠 Brain</h2><p class=badge>built {b.get('built_at','?')}</p>
<p><span class='badge'>engrams {st.get('engrams')}</span> <span class='badge'>by_type {st.get('by_type')}</span>
<span class='badge'>associations {st.get('associations')}</span> <span class='badge'>consolidated {st.get('consolidated_groups')}</span></p>
<p>{timeline}</p>
<h3>Concepts</h3><table><tr><th>name</th><th>mentions</th><th>importance</th><th>kind</th></tr>{concepts}</table>
<h3>Edges (co-occurrence)</h3><ul style='font-size:13px'>{edges}</ul>
<h3>Topics</h3><div class=grid>{topics}</div>
<p><a href='/'>← back</a> · <a href='/dataset'>dataset</a> · <a href='/search'>recall</a></p>"""
            self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8"); self.end_headers()
            self.wfile.write(page.encode())
        elif self.path.startswith("/api/context"):
            q=urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("q",[""])[0]
            from rag_engine.engram.retriever import find_pack
            pack=find_pack(OUT)
            if not pack.exists() or not q:
                self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers()
                self.wfile.write(json.dumps({"context":"","stats":{"error":"no engram pack or empty query"}}).encode()); return
            try:
                from rag_engine.engram.context import context_for_query
                ctx, stats = context_for_query(pack, q, k=8)  # touch+save inside -> RL loop
                self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers()
                self.wfile.write(json.dumps({"context":ctx,"stats":stats}).encode())
            except Exception as ex:
                self.send_response(500); self.send_header("Content-Type","application/json"); self.end_headers()
                self.wfile.write(json.dumps({"error":str(ex)}).encode())
        elif self.path.startswith("/api/recall"):
            q=urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("q",[""])[0]
            from rag_engine.engram.retriever import find_pack
            pack=find_pack(OUT)
            hits=[]
            if pack.exists() and q:
                try:
                    from rag_engine.engram.retriever import EngramRetriever
                    r=EngramRetriever(pack)
                    for h in r.recall(q, k=8):  # touch=True + save -> RL loop feeds the scheduler
                        e=h["engram"]
                        hits.append({"id":e["id"],"type":e["type"],"activation":h["activation"],
                                     "importance":e["importance"],"strength":e["strength"],
                                     "keywords":e.get("keywords",[]),"entities":e.get("entities",[]),
                                     "text":e["text"][:800],
                                     "source":e["sources"][0]["title"] if e["sources"] else "?"})
                    r.save()
                except Exception as ex:
                    self.send_response(500); self.send_header("Content-Type","application/json"); self.end_headers()
                    self.wfile.write(json.dumps({"error":str(ex)}).encode()); return
            self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers()
            self.wfile.write(json.dumps({"hits":hits}).encode())
        elif self.path.startswith("/search"):
            self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8"); self.end_headers()
            page = r"""<form>Query <input name=q><button>Search</button></form><div id=res></div><script>
const p=new URLSearchParams(location.search); const q=p.get('q');
function render(hits, mode){document.getElementById('res').innerHTML=hits.map(h=>mode=='engram'
 ?`<div style='border:1px solid #333;margin:8px;padding:8px'><b>[${h.activation}] ${h.type}</b> imp=${h.importance} str=${h.strength} — ${h.source}<br><span style='color:#9aa0a6;font-size:12px'>${(h.keywords||[]).join(', ')}</span><pre>${h.text.slice(0,600)}</pre></div>`
 :`<div style='border:1px solid #333;margin:8px;padding:8px'><b>${h.title}</b> ${h.doc_type}<pre>${h.text.slice(0,600)}</pre></div>`).join('')}
if(q){fetch('/api/recall?q='+encodeURIComponent(q)).then(r=>r.json()).then(j=>{
 if(j.hits&&j.hits.length){render(j.hits,'engram')}
 else{return fetch('/api/search?q='+encodeURIComponent(q)).then(r=>r.json()).then(j2=>render(j2.hits||[],'kw'))}
}).catch(()=>{})} </script>"""
            self.wfile.write(page.encode())
        elif self.path.startswith("/api/search"):
            q=urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("q",[""])[0]
            import json as js
            jp=OUT/"rag_dataset.jsonl"
            hits=[]
            if jp.exists() and q:
                for line in jp.read_text(encoding="utf-8").splitlines():
                    j=js.loads(line)
                    if q.lower() in j["text"].lower():
                        hits.append({"title":j["title"],"doc_type":j["doc_type"],"text":j["text"]})
                    if len(hits)>=20: break
            self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers()
            self.wfile.write(js.dumps({"hits":hits}).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        if not self._guard():
            return
        if self.path=="/upload":
            max_bytes=int(MAX_UPLOAD_MB*1024*1024)
            try: clen=int(self.headers.get("Content-Length",0) or 0)
            except ValueError: clen=0
            if clen>max_bytes:
                self.send_error(413,f"upload exceeds {MAX_UPLOAD_MB:g} MB cap"); return
            count=0
            for item in parse_multipart(self):
                if item.filename:
                    fname=pathlib.Path(item.filename.replace("\\","/")).name
                    if (not fname or fname in (".","..") or len(fname)>200 or any(ord(c)<32 for c in fname)):
                        continue
                    ext=pathlib.Path(fname).suffix.lower()
                    sub="documents"
                    if ext in (".mp4",".mkv",".avi",".mov",".webm",".mp3",".wav",".m4a",".flac",".ogg"): sub="videos"
                    elif ext in (".png",".jpg",".jpeg",".webp",".bmp",".tiff",".gif",".heic"): sub="photos"
                    elif ext in (".epub",".mobi"): sub="books"
                    elif ext in (".md",".txt",".rst",".json",".yaml"): sub="notes"
                    elif ext in (".py",".js",".ts",".java",".cpp",".c",".go",".rs"): sub="code"
                    dest=DROP/sub; dest.mkdir(parents=True, exist_ok=True)
                    out=dest/fname
                    # stream to avoid RAM; enforce per-file cap
                    written=0; too_big=False
                    with open(out, "wb") as f:
                        while True:
                            chunk=item.file.read(1<<20)
                            if not chunk: break
                            written+=len(chunk)
                            if written>max_bytes:
                                too_big=True; break
                            f.write(chunk)
                    if too_big:
                        out.unlink(missing_ok=True)
                        self.send_error(413,f"file exceeds {MAX_UPLOAD_MB:g} MB cap"); return
                    count+=1
            self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers()
            self.wfile.write(json.dumps({"msg": f"Uploaded {count} → 01_drop_here/"}).encode())
        elif self.path=="/build":
            length=int(self.headers.get('Content-Length',0))
            body=json.loads(self.rfile.read(length).decode() or "{}")
            urls=[l.strip() for l in body.get("urls","").splitlines() if l.strip().startswith("http")]
            cs=int(body.get("chunk_size",800)); ov=int(body.get("overlap",150)); mode=body.get("mode","recursive"); emb=body.get("embedding","tfidf"); fmt=body.get("fmt","jsonl")
            if urls: (DROP/"links.txt").write_text("\n".join(urls), encoding="utf-8")
            from rag_engine.config import PipelineConfig
            from rag_engine.pipeline import RAGPipeline
            cfg=PipelineConfig(input_paths=[DROP], url_list=urls, output_dir=OUT, chunk_size=cs, chunk_overlap=ov, chunk_mode=mode, embedding_model=emb, output_formats=[fmt])
            pipe=RAGPipeline(cfg)
            try:
                res=pipe.run()
                if res:
                    _,_,manifest=res
                    if fmt=="engram":
                        pack=OUT/"engram_pack.jsonl"; brain=OUT/"brain.json"
                        prev=""
                        if brain.exists():
                            b=json.loads(brain.read_text(encoding="utf-8"))
                            prev=json.dumps({"stats":b.get("stats",{}),"top_concepts":[c["name"] for c in b.get("concepts",[])[:10]]}, indent=2)
                        out={"msg": f"Built {manifest.get('engrams','?')} engrams (+ brain.json) from {manifest['files_discovered']} files", "manifest": manifest, "preview": prev}
                    else:
                        jp=OUT/"rag_dataset.jsonl"
                        prev=""
                        if jp.exists():
                            prev="\n".join(jp.read_text(encoding="utf-8").splitlines()[:1])[:1200]
                        out={"msg": f"Built {manifest['chunks']} chunks from {manifest['files_discovered']} files", "manifest": manifest, "preview": prev}
                else:
                    out={"msg": "No files in 01_drop_here/"}
            except Exception as e:
                import traceback; traceback.print_exc()
                out={"msg": f"Build failed: {e}"}
            self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers()
            self.wfile.write(json.dumps(out, indent=2).encode())
        else: self.send_error(404)

    def log_message(self, fmt, *args):
        print(f"[web] {fmt % args}")

if __name__ == "__main__":
    for sub in ["videos","photos","documents","books","notes","code"]:
        (DROP/sub).mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    port=8000
    httpd=HTTPServer(("127.0.0.1", port), Handler)
    url=f"http://127.0.0.1:{port}"
    print(f"[web_drop] {DROP.resolve()} -> {OUT.resolve()}")
    print(f"[web_drop] token: {TOKEN}")
    print(f"[web_drop] upload cap: {MAX_UPLOAD_MB:g} MB (NOVIUM_WEB_MAX_MB) | host allowlist: {sorted(ALLOWED_HOSTS)}")
    print(f"[web_drop] Open {url}/?token={TOKEN}")
    try:
        threading.Timer(0.7, lambda: webbrowser.open(f"{url}/?token={TOKEN}")).start()
    except: pass
    try: httpd.serve_forever()
    except KeyboardInterrupt: print("\nStopped")
