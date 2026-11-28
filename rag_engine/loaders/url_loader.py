from pathlib import Path
import time, logging
from .base import Document
from ..utils.helpers import clean_text

logger = logging.getLogger("rag_engine")

class UrlLoader:
    def load_url(self, url: str, retries: int = 3) -> Document | None:
        try:
            import requests
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError("pip install requests beautifulsoup4 lxml")
        headers={"User-Agent":"Mozilla/5.0 (RAG-Engine) AppleWebKit/537.36","Accept":"text/html,application/xhtml+xml"}
        last_exc=None
        for attempt in range(retries):
            try:
                r = requests.get(url, headers=headers, timeout=20, allow_redirects=True)
                r.raise_for_status()
                # handle charset
                r.encoding = r.apparent_encoding or "utf-8"
                html = r.text
                soup = BeautifulSoup(html, "lxml")
                for tag in soup(["script","style","noscript","header","footer","nav","aside","form","iframe"]):
                    tag.decompose()
                title=""
                if soup.title and soup.title.string:
                    title=soup.title.string.strip()
                # readability-like: prefer article/main, fallback to body
                main = soup.find("article") or soup.find("main") or soup.find(attrs={"role":"main"}) or soup.body
                text = main.get_text(separator="\n") if main else soup.get_text(separator="\n")
                text = clean_text(text)
                if len(text) < 100:
                    # fallback: extract p tags
                    ps = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
                    text = clean_text("\n\n".join([p for p in ps if len(p)>30]))
                if not text:
                    return None
                # truncate very long
                if len(text) > 80000:
                    text = text[:80000] + "\n\n[truncated]"
                links = [a.get("href") for a in soup.find_all("a", href=True) if a.get("href","").startswith("http")][:10]
                return Document(content=text, source=url, doc_type="link", title=title or url, metadata={"url": url, "links": links, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            except Exception as e:
                last_exc=e
                if attempt < retries-1:
                    time.sleep(1.5*(attempt+1))
                    continue
                logger.warning(f"URL {url}: {e}")
        return Document(content=f"[Failed to fetch {url}: {last_exc}]", source=url, doc_type="link", title=url, metadata={"error": str(last_exc), "url": url})

    def load_urls(self, urls: list[str]) -> list[Document]:
        docs=[]
        for u in urls:
            try:
                d=self.load_url(u)
                if d: docs.append(d)
            except Exception as e:
                docs.append(Document(content=f"[Failed {u}: {e}]", source=u, doc_type="link", title=u, metadata={"error": str(e)}))
        return docs
