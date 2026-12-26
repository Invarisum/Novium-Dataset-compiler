import re, hashlib, logging
from dataclasses import dataclass
from ..utils.helpers import estimate_tokens, chunk_with_cpp, chunk_token_cpp, content_hash

logger = logging.getLogger("rag_engine")

@dataclass
class Chunk:
    id: str
    text: str
    source: str
    doc_type: str
    title: str
    chunk_index: int
    metadata: dict

class Chunker:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150, respect_code: bool = True, mode: str = "recursive", min_chunk_chars: int = 80):
        self.chunk_size = chunk_size
        self.overlap = chunk_overlap
        self.respect_code = respect_code
        self.mode = mode
        self.min_chunk_chars = min_chunk_chars

    # ---------- helpers ----------
    def _split_preserving_code(self, text: str) -> list[tuple[str,str]]:
        parts = re.split(r"(```.*?```)", text, flags=re.DOTALL)
        blocks=[]
        for p in parts:
            if not p: continue
            if p.startswith("```"):
                blocks.append(("code", p))
            else:
                blocks.append(("text", p))
        return blocks

    def _split_tables(self, text: str) -> list[str]:
        lines=text.split("\n")
        out=[]; buf=[]
        in_table=False
        for line in lines:
            is_table = "|" in line and line.count("|")>=2
            if is_table and not in_table:
                if buf: out.append("\n".join(buf)); buf=[]
                in_table=True; buf.append(line)
            elif is_table and in_table:
                buf.append(line)
            elif not is_table and in_table:
                buf.append(line)
                out.append("\n".join(buf)); buf=[]; in_table=False
            else:
                buf.append(line)
        if buf: out.append("\n".join(buf))
        return out

    def _recursive_split(self, text: str) -> list[str]:
        # C++ fast path for non-table text
        if not self._is_table_heavy(text):
            cpp_res = chunk_with_cpp(text, self.chunk_size, self.overlap)
            if cpp_res is not None:
                return cpp_res
        if len(text) <= self.chunk_size:
            return [text]
        if self._is_table_heavy(text):
            blocks=self._split_tables(text)
            if len(blocks)>1:
                res=[]
                for b in blocks:
                    if len(b) <= self.chunk_size:
                        res.append(b)
                    else:
                        # try C++ for block
                        cr = chunk_with_cpp(b, self.chunk_size, self.overlap)
                        if cr is not None: res.extend(cr)
                        else: res.extend(self._recursive_split(b))
                return self._with_overlap(res)
        for sep in ["\n\n", "\n", ". ", " "]:
            if sep in text:
                pieces = text.split(sep)
                chunks=[]; cur=""
                for i, piece in enumerate(pieces):
                    add = piece + (sep if i < len(pieces)-1 and sep.strip() else "")
                    if len(cur) + len(add) <= self.chunk_size:
                        cur += add
                    else:
                        if cur.strip():
                            chunks.append(cur.strip())
                            if self.overlap and chunks:
                                overlap_text = cur[-self.overlap:]
                                sp = overlap_text.find(" ")
                                if sp != -1 and sp < len(overlap_text)//2:
                                    overlap_text = overlap_text[sp+1:]
                                cur = overlap_text + add
                            else:
                                cur = add
                        else:
                            if len(add) > self.chunk_size:
                                for j in range(0, len(add), self.chunk_size - self.overlap):
                                    c = add[j:j+self.chunk_size]
                                    if c.strip(): chunks.append(c.strip())
                                cur=""
                            else:
                                cur=add
                if cur.strip(): chunks.append(cur.strip())
                final=[]
                for c in chunks:
                    if len(c) > self.chunk_size*1.3:
                        cr = chunk_with_cpp(c, self.chunk_size, self.overlap)
                        if cr is not None: final.extend(cr)
                        else: final.extend(self._recursive_split(c))
                    else:
                        final.append(c)
                return self._with_overlap(final)
        return [text[i:i+self.chunk_size] for i in range(0, len(text), self.chunk_size - self.overlap)]

    def _is_table_heavy(self, text: str) -> bool:
        return text.count("|") > 10 and "\n" in text

    def _with_overlap(self, chunks: list[str]) -> list[str]:
        if self.overlap<=0 or len(chunks)<=1:
            return chunks
        out=[chunks[0]]
        for i in range(1,len(chunks)):
            prev=out[-1]; cur=chunks[i]
            if not cur.startswith(prev[-self.overlap//2:].strip()) and len(prev) >= self.overlap:
                tail = prev[-self.overlap:].lstrip()
                if tail and tail not in cur:
                    cur = tail[-self.overlap//2:] + " " + cur if len(tail)>20 else cur
            out.append(cur)
        return out

    def _token_split(self, text: str) -> list[str]:
        # C++ fast path
        cpp_res = chunk_token_cpp(text, self.chunk_size, self.overlap)
        if cpp_res is not None:
            return cpp_res
        tokens = estimate_tokens(text)
        if tokens <= self.chunk_size//4:
            return [text]
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks=[]; cur=""; cur_tokens=0
        target_tokens = self.chunk_size//4
        overlap_tokens = self.overlap//4
        for sent in sentences:
            st = estimate_tokens(sent)
            if cur_tokens + st <= target_tokens:
                cur += (" " if cur else "") + sent
                cur_tokens += st
            else:
                if cur: chunks.append(cur.strip())
                if overlap_tokens and cur:
                    ol_chars = overlap_tokens*4
                    tail = cur[-ol_chars:]
                    sp = tail.find(" ")
                    if sp!=-1: tail=tail[sp+1:]
                    cur = tail + " " + sent
                    cur_tokens = estimate_tokens(cur)
                else:
                    cur = sent; cur_tokens = st
                if cur_tokens > target_tokens:
                    for j in range(0, len(sent), self.chunk_size - self.overlap):
                        chunks.append(sent[j:j+self.chunk_size])
                    cur=""; cur_tokens=0
        if cur.strip(): chunks.append(cur.strip())
        return chunks

    def chunk_document(self, doc, doc_id_prefix: str = "") -> list[Chunk]:
        text = doc.content or ""
        source = doc.source
        if not text.strip():
            return []
        if self.mode == "token":
            raw_chunks = self._token_split(text)
        elif self.mode == "semantic" and len(text) > self.chunk_size*2:
            raw_chunks = self._semantic_split(text)
        else:
            if self.respect_code and "```" in text:
                blocks = self._split_preserving_code(text)
                pieces=[]
                for typ, block in blocks:
                    if typ=="code":
                        if len(block) <= self.chunk_size*1.2:
                            pieces.append(block)
                        else:
                            lines = block.split("\n")
                            cur=""; header=lines[0] if lines and lines[0].startswith("```") else ""
                            for l in lines:
                                if len(cur)+len(l)+1 <= self.chunk_size:
                                    cur += l + "\n"
                                else:
                                    if cur.strip(): pieces.append(cur.strip())
                                    cur = (header+"\n" if header and "```" not in cur else "") + l + "\n"
                            if cur.strip(): pieces.append(cur.strip())
                    else:
                        cr = chunk_with_cpp(block, self.chunk_size, self.overlap)
                        if cr is not None: pieces.extend(cr)
                        else: pieces.extend(self._recursive_split(block))
                raw_chunks = [p for p in pieces if p.strip()]
            else:
                cr = chunk_with_cpp(text, self.chunk_size, self.overlap)
                if cr is not None: raw_chunks = cr
                else: raw_chunks = self._recursive_split(text)
        merged=[]
        for c in raw_chunks:
            c=c.strip()
            if not c: continue
            if merged and len(c) < self.min_chunk_chars:
                merged[-1] = merged[-1] + "\n" + c
            else:
                merged.append(c)
        chunks=[]
        for idx, t in enumerate(merged):
            page_no=None
            if doc.pages and len(doc.pages)>1:
                for pi, pg in enumerate(doc.pages):
                    if pg and pg.strip() and pg.strip()[:60] in t[:200]:
                        page_no=pi+1; break
            # C++ content hash if available, else hashlib
            cid = content_hash(f"{source}::{idx}::{t[:64]}")[:12]
            try:
                import hashlib as _hl
                cid = _hl.md5(f"{source}::{idx}::{t[:64]}".encode()).hexdigest()[:12]
            except: pass
            meta={**doc.metadata, "char_len": len(t), "est_tokens": estimate_tokens(t)}
            if page_no: meta["page"] = page_no
            chunks.append(Chunk(id=f"{doc_id_prefix}{cid}", text=t, source=source, doc_type=doc.doc_type, title=doc.title, chunk_index=idx, metadata=meta))
        return chunks

    # embedding-aware semantic splitter: groups sentences by cosine similarity,
    # breaks when similarity drops (needs sentence-transformers; degrades to
    # paragraph packing when unavailable)
    def _semantic_split(self, text: str) -> list[str]:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if not sents:
            return [text]
        try:  # sentence-transformers optional
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("all-MiniLM-L6-v2")
            embs = model.encode(sents, normalize_embeddings=True, show_progress_bar=False)
            import numpy as np
            embs = np.asarray(embs, dtype="float32")
        except Exception:
            # degrade to paragraph packing
            paras = [p for p in text.split("\n\n") if p.strip()]
            raw_chunks = []; cur = ""
            for p in paras:
                if len(cur) + len(p) + 2 <= self.chunk_size:
                    cur += ("\n\n" if cur else "") + p
                else:
                    if cur:
                        raw_chunks.append(cur)
                    cur = p
                if len(cur) > self.chunk_size:
                    cr = chunk_with_cpp(cur, self.chunk_size, self.overlap)
                    if cr is not None:
                        raw_chunks.extend(cr)
                    else:
                        raw_chunks.extend(self._recursive_split(cur))
                    cur = ""
            if cur:
                raw_chunks.append(cur)
            return raw_chunks
        # greedily pack sentences while adjacent cosine similarity stays high
        chunks = []; cur = [sents[0]]
        for i in range(1, len(sents)):
            sim = float(embs[i - 1] @ embs[i])  # normalized -> cosine
            cur_text = " ".join(cur + [sents[i]])
            if sim < 0.45 and len(cur_text) > self.chunk_size * 0.5:
                chunks.append(" ".join(cur)); cur = [sents[i]]
            else:
                cur.append(sents[i])
                if len(" ".join(cur)) > self.chunk_size:
                    chunks.append(" ".join(cur[:-1])); cur = [sents[i]]
        if cur:
            chunks.append(" ".join(cur))
        return [c for c in chunks if c.strip()]
