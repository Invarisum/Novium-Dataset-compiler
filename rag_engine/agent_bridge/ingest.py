"""Agent bridge — ingest: parse the Novium Operator Skill's memory formats.

Turns the agent's memory layer into compiler-ready Chunks:

- ``.novium/memory/decisions.md``  -> decision traces (episodic, dated)
- ``.novium/memory/learnings.md``  -> learning traces (semantic, one per line, sourced)
- ``.novium/context/*.json``       -> checkpoint traces (episodic)
- ``.skill/skills/*.md``           -> skill procedures (procedural)
- ``.skill/*.md`` + ``AGENTS.md``  -> core operator doctrine (procedural)

Every chunk carries source provenance (path + line) per the skill's creed
"every claim cites its source".
"""
import json, re, pathlib
from datetime import datetime, timezone

from ..chunking.chunker import Chunk

_DATE_RE = re.compile(r"(20\d{2}-\d{2}-\d{2})")
# leading "- key: value" lines of a structured memory entry
_ENTRY_FIELD_RE = re.compile(r"^\s*-\s*([A-Za-z_]+)\s*:\s*(.*)\s*$")
_HISTORICAL_HINTS = ("history", "old", "previous", "supersed", "why did we switch", "used to", "formerly")


def _now():
    return time_iso()


def _parse_entry_fields(body: str) -> dict:
    """Extract structured '- key: value' fields from the head of a memory entry.

    Recognises: id, tags, source, status (active | superseded-by <id>).
    Returns the fields plus the body with the field lines stripped.
    """
    fields = {}
    lines = body.splitlines()
    keep = []
    for ln in lines:
        m = _ENTRY_FIELD_RE.match(ln)
        if m and not keep:  # only leading field lines count
            fields[m.group(1).strip()] = m.group(2).strip()
        else:
            keep.append(ln)
    status = fields.get("status", "").strip()
    superseded_by = ""
    if status.startswith("superseded-by"):
        parts = status.split(None, 1)
        superseded_by = parts[1].strip() if len(parts) > 1 else ""
        fields["status"] = "superseded"
    fields["superseded_by"] = superseded_by
    clean_body = "\n".join(keep).strip()
    return fields, clean_body


def time_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mk(cid, text, kind, doc_type, src, idx=0, extra=None):
    meta = {"ingested_at": time_iso(), "kind": kind, "source_path": str(src)}
    if extra:
        meta.update(extra)
    return Chunk(id=cid, text=text, source=str(src), doc_type=doc_type,
                 title=pathlib.Path(src).name, chunk_index=idx, metadata=meta)


def _split_md_entries(path: pathlib.Path):
    """Split a markdown file into blocks: by '## '/'# ' headings, else by '- ' bullets."""
    if not path.exists():
        return
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    blocks, buf, head = [], [], None
    for ln in lines:
        if re.match(r"^#{1,2} ", ln):
            if buf:
                yield head, "\n".join(buf).strip()
            head, buf = ln.strip("# ").strip(), []
        elif ln.strip():
            buf.append(ln)
        elif buf:
            blocks.append((head, "\n".join(buf).strip()))
            yield head, "\n".join(buf).strip()
            buf, head = [], None
    if buf:
        yield head, "\n".join(buf).strip()


def iter_agent_chunks(agent_root):
    """Yield Chunks from an operator-skill project root."""
    root = pathlib.Path(agent_root)
    n = 0

    # decisions -> episodic traces (with structured entry fields: id/tags/source/status)
    dec = root / ".novium" / "memory" / "decisions.md"
    for head, body in _split_md_entries(dec):
        body = body.strip()
        if len(body) < 20:
            continue
        fields, clean_body = _parse_entry_fields(body)
        text = f"{head}. {clean_body}" if head else clean_body
        if len(text) < 20:
            continue
        date = _DATE_RE.search(head or "") or _DATE_RE.search(text)
        entry_id = fields.get("id") or f"dec-{n:06d}"
        n += 1
        yield _mk(entry_id, text, "decision", "decision", dec, idx=n,
                  extra={"at": date.group(1)[:7].replace("-", "-") if date else "",
                         "date": date.group(1) if date else "",
                         "entry_id": entry_id,
                         "tags": fields.get("tags", ""),
                         "source": fields.get("source", ""),
                         "status": fields.get("status", "active"),
                         "superseded_by": fields.get("superseded_by", ""),
                         "block": fields.get("block", "")})

    # learnings -> one trace per line (sourced)
    learn = root / ".novium" / "memory" / "learnings.md"
    if learn.exists():
        for i, ln in enumerate(learn.read_text(encoding="utf-8", errors="ignore").splitlines()):
            ln = ln.strip()
            if len(ln) < 15 or ln.startswith("#"):
                continue
            n += 1
            yield _mk(f"lea-{n:06d}", ln, "learning", "learning", learn, idx=n)

    # context-save checkpoints -> episodic
    ctx_dir = root / ".novium" / "context"
    if ctx_dir.exists():
        for jf in sorted(ctx_dir.glob("*.json")):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            n += 1
            yield _mk(f"chk-{n:06d}", json.dumps(data, ensure_ascii=False)[:1500], "checkpoint",
                      "checkpoint", jf, idx=n)

    # skills -> procedural
    skills_dir = root / ".skill" / "skills"
    if skills_dir.exists():
        for sf in sorted(skills_dir.glob("*.md")):
            n += 1
            yield _mk(f"skl-{n:06d}", sf.read_text(encoding="utf-8", errors="ignore"),
                      "skill", "code", sf, idx=n)

    # core doctrine -> procedural
    for cf in sorted((root / ".skill").glob("*.md")):
        n += 1
        yield _mk(f"core-{n:06d}", cf.read_text(encoding="utf-8", errors="ignore"),
                  "core", "code", cf, idx=n)
    agents = root / "AGENTS.md"
    if agents.exists():
        n += 1
        yield _mk(f"core-{n:06d}", agents.read_text(encoding="utf-8", errors="ignore"),
                  "core", "code", agents, idx=n)


def source_files(agent_root) -> list[pathlib.Path]:
    """Every file the ingest reads — used for staleness detection."""
    root = pathlib.Path(agent_root)
    pats = [root / ".novium" / "memory" / "decisions.md",
            root / ".novium" / "memory" / "learnings.md",
            root / ".novium" / "memory" / "index.md",
            root / "AGENTS.md"]
    out = [p for p in pats if p.exists()]
    ctx = root / ".novium" / "context"
    if ctx.exists():
        out += sorted(ctx.glob("*.json"))
    sk = root / ".skill" / "skills"
    if sk.exists():
        out += sorted(sk.glob("*.md"))
    if (root / ".skill").exists():
        out += sorted((root / ".skill").glob("*.md"))
    return out
