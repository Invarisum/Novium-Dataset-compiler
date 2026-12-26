"""YouTube loader: URL detection + graceful skip when yt-dlp is absent."""
import pathlib, sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag_engine.loaders.youtube_loader import YouTubeLoader, is_youtube

YT_URLS = [
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://youtu.be/dQw4w9WgXcQ",
    "https://www.youtube.com/embed/dQw4w9WgXcQ",
]
NON_YT = ["https://example.com/page", "https://github.com/Invarisum/foo", "not a url"]


def test_is_youtube():
    for u in YT_URLS:
        assert is_youtube(u), u
    for u in NON_YT:
        assert not is_youtube(u), u
    print("PASS is_youtube")


def test_youtube_loader_skip_without_ytdlp():
    """Without yt-dlp, load_url returns an error doc instead of crashing."""
    yt = YouTubeLoader()
    assert yt.can_load_url("https://youtu.be/dQw4w9WgXcQ")
    assert not yt.can_load_url("https://example.com")
    doc = yt.load_url("https://youtu.be/dQw4w9WgXcQ")
    assert doc is not None
    assert doc.doc_type == "video"
    assert "yt-dlp" in doc.content or doc.metadata.get("error")
    print("PASS youtube loader graceful skip", doc.content[:60])


if __name__ == "__main__":
    test_is_youtube()
    test_youtube_loader_skip_without_ytdlp()
    print("ALL YOUTUBE TESTS PASSED")
