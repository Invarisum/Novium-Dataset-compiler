"""Video-transcript loader — .srt / .vtt subtitle files become episodic traces.

"Read some video transcripts" ingestion: drop subtitle files into the drop
zone / pack sources; timestamps are preserved per cue and summarized into the
document metadata so recall can ground answers in where-in-the-video.
"""
import re, pathlib
from datetime import timedelta
from typing import List
from .base import BaseLoader, Document

_TIME_RE = re.compile(r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})")


def _seconds(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _fmt(sec: float) -> str:
    td = timedelta(seconds=int(sec))
    return str(td)


def parse_cues(text: str) -> list[tuple[float, float, str]]:
    """SRT/VTT -> [(start_sec, end_sec, text)] — tolerant of numbering blocks."""
    cues = []
    lines = text.replace("\r\n", "\n").split("\n")
    i = 0
    cur_start = cur_end = None
    buf: list[str] = []
    while i <= len(lines):
        line = lines[i] if i < len(lines) else ""
        m = _TIME_RE.search(line)
        if m:
            if cur_start is not None and buf:
                cues.append((cur_start, cur_end, " ".join(buf).strip()))
            cur_start = _seconds(*m.groups()[:4])
            cur_end = _seconds(*m.groups()[4:])
            buf = []
            i += 1
            continue
        if line.strip() == "" or line.strip().isdigit() or line.strip().upper().startswith("WEBVTT"):
            if cur_start is not None and buf:
                cues.append((cur_start, cur_end, " ".join(buf).strip()))
            cur_start = cur_end = None
            buf = []
        elif cur_start is not None:
            clean = re.sub(r"<[^>]+>", "", line).strip()
            if clean:
                buf.append(clean)
        i += 1
    return [(a, b, t) for a, b, t in cues if t]


class TranscriptLoader(BaseLoader):
    supported_exts = {".srt", ".vtt"}

    def load(self, path: pathlib.Path) -> List[Document]:
        text = path.read_text(encoding="utf-8", errors="ignore")
        cues = parse_cues(text)
        if not cues:
            return []
        total = max(c[1] for c in cues)
        stamped = [f"[{_fmt(a)}] {t}" for a, b, t in cues]
        doc = Document(
            content=self._truncate("\n".join(stamped)),
            source=str(path),
            doc_type="video",
            title=path.stem.replace("-", " ").replace("_", " "),
            metadata={
                "transcript": True,
                "cues": len(cues),
                "duration_sec": round(total, 1),
                "duration": _fmt(total),
                "ext": path.suffix.lower(),
                "ingested_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
            },
        )
        return [doc]
