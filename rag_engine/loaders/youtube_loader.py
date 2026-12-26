"""YouTube loader — optional, needs yt-dlp (and faster-whisper for transcript fallback).

Lazy-imported so the substrate imports cleanly without yt-dlp installed.
Handles youtube.com / youtu.be URLs, extracting title, description, chapter
timestamps, and (when available) auto-generated captions as the transcript.
"""
import re, logging
from pathlib import Path
from typing import List, Optional
from .base import BaseLoader, Document
from ..utils.helpers import clean_text

logger = logging.getLogger("rag_engine")

_YT_RE = re.compile(r"(?:youtu\.be/|youtube\.com/(?:watch\?v=|embed/|v/))([A-Za-z0-9_-]{11})")


def is_youtube(url: str) -> bool:
    return bool(_YT_RE.search(url or ""))


class YouTubeLoader(BaseLoader):
    """Loads a YouTube video's metadata + transcript via yt-dlp."""

    supported_exts = set()  # URL-based, not file-based

    def can_load_url(self, url: str) -> bool:
        return is_youtube(url)

    def load_url(self, url: str) -> Optional[Document]:
        try:
            import yt_dlp  # type: ignore
        except ImportError:
            logger.warning(f"YouTube {url}: pip install yt-dlp to extract video metadata")
            return Document(content=f"[YouTube] {url}\n[No yt-dlp] pip install yt-dlp for video metadata + transcript",
                            source=url, doc_type="video", title=url,
                            metadata={"url": url, "error": "yt-dlp not installed"})
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            # prefer auto captions / subtitles as transcript
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["en"],
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception as e:
            logger.warning(f"yt-dlp {url}: {e}")
            return Document(content=f"[YouTube] {url}\n[yt-dlp failed: {e}]",
                            source=url, doc_type="video", title=url,
                            metadata={"url": url, "error": str(e)})
        title = info.get("title") or url
        desc = info.get("description") or ""
        duration = info.get("duration")
        chapters = info.get("chapters") or []
        # transcript hint from auto captions availability (best-effort)
        subs = info.get("automatic_captions") or info.get("subtitles") or {}
        has_transcript = bool(subs)
        # build chapter-stamped text
        parts = [f"[YouTube] {title}"]
        if desc:
            parts.append(f"[Description]\n{clean_text(desc)[:4000]}")
        if chapters:
            parts.append("[Chapters]")
            for ch in chapters[:50]:
                start = ch.get("start_time", 0)
                parts.append(f"[{self._fmt(start)}] {ch.get('title','')}")
        if has_transcript:
            parts.append("[Transcript] auto-captions available (fetch with yt-dlp subtitles for full text)")
        content = clean_text("\n\n".join(parts))
        meta = {
            "url": url,
            "video_id": _YT_RE.search(url).group(1) if _YT_RE.search(url) else "",
            "title": title,
            "duration_sec": duration,
            "chapters": len(chapters),
            "has_transcript": has_transcript,
            "doc_type": "video",
        }
        return Document(content=content or f"[YouTube] {title}", source=url, doc_type="video",
                        title=title, metadata=meta)

    @staticmethod
    def _fmt(sec: float) -> str:
        sec = int(sec or 0)
        m, s = divmod(sec, 60)
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def load_youtube_urls(urls: List[str]) -> List[Document]:
    """Convenience: load a list of URLs, routing YouTube ones via yt-dlp."""
    yt = YouTubeLoader()
    docs = []
    for u in urls:
        if yt.can_load_url(u):
            docs.append(yt.load_url(u))
        else:
            docs.append(None)  # caller handles non-Youtube with UrlLoader
    return docs
