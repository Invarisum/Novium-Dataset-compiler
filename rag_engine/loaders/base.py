from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

@dataclass
class Document:
    content: str
    source: str
    doc_type: str
    title: str = ""
    metadata: dict = field(default_factory=dict)
    pages: Optional[List[str]] = None

class BaseLoader:
    supported_exts: set[str] = set()
    def can_load(self, path: Path) -> bool:
        return path.suffix.lower() in self.supported_exts
    def load(self, path: Path) -> List[Document]:
        raise NotImplementedError
    def _truncate(self, text: str, max_chars: int = 2_000_000) -> str:
        if len(text) > max_chars:
            return text[:max_chars] + "\n\n[truncated]"
        return text

class LoaderRegistry:
    def __init__(self):
        self.loaders: list[BaseLoader] = []
        self._ext_map: dict[str, BaseLoader] = {}
    def register(self, loader: BaseLoader):
        self.loaders.append(loader)
        for ext in loader.supported_exts:
            self._ext_map[ext] = loader
    def for_path(self, path: Path) -> Optional[BaseLoader]:
        ext = path.suffix.lower()
        if ext in self._ext_map:
            return self._ext_map[ext]
        for l in self.loaders:
            if l.can_load(path):
                return l
        return None
    def supported_extensions(self) -> set[str]:
        return set(self._ext_map.keys())
