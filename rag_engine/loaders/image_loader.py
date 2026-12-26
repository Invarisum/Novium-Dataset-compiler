from pathlib import Path
import logging
from .base import BaseLoader, Document
from ..utils.helpers import clean_text

logger = logging.getLogger("rag_engine")

# HEIC support via pillow‑heif (optional)
_HEIF_AVAILABLE = False
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    _HEIF_AVAILABLE = True
except ImportError:
    pass

class ImageLoader(BaseLoader):
    supported_exts = {".png",".jpg",".jpeg",".webp",".bmp",".tiff",".tif",".gif",".heic",".heif"}
    def __init__(self, langs: str = "eng"):
        self.langs = langs
    def load(self, path: Path):
        text_parts=[]
        ocr_text=""
        # EXIF
        exif_info=""
        try:
            from PIL import Image, ExifTags
            img = Image.open(str(path))
            exif_info = f"size={img.size} mode={img.mode} format={img.format}"
            try:
                exif = img.getexif()
                if exif:
                    tags = {ExifTags.TAGS.get(k,k): str(v)[:120] for k,v in exif.items() if k in ExifTags.TAGS}
                    if tags:
                        exif_info += " | " + ", ".join([f"{k}={v}" for k,v in list(tags.items())[:6]])
            except: pass
        except Exception as e:
            logger.debug(f"image {path.name} PIL: {e}")
        # OCR with preprocessing
        try:
            from PIL import Image
            import pytesseract
            img = Image.open(str(path))
            if img.mode not in ("RGB","L"):
                img = img.convert("RGB")
            # preprocess: upscale small images, grayscale
            if max(img.size) < 800:
                img = img.resize((img.size[0]*2, img.size[1]*2))
            # try orientations: simple
            try:
                import PIL.ImageOps
                img = PIL.ImageOps.grayscale(img)
            except: pass
            ocr_text = pytesseract.image_to_string(img, lang=self.langs)
            ocr_text = clean_text(ocr_text)
            if ocr_text:
                text_parts.append(f"[OCR]\n{ocr_text}")
            else:
                text_parts.append(f"[No OCR text detected]")
        except ImportError:
            text_parts.append("[No OCR] pip install pytesseract + install tesseract-ocr binary for text extraction")
        except Exception as e:
            logger.debug(f"OCR {path.name}: {e}")
            text_parts.append(f"[OCR failed: {e}]")
        # fallback caption / metadata
        if exif_info:
            text_parts.append(f"[Image] {path.name} | {exif_info}")
        else:
            text_parts.append(f"[Image] {path.name}")
        # also filename as context
        if path.stem.lower().replace("_"," ").replace("-"," ").strip():
            text_parts.append(f"[Filename] {path.stem}")

        content = clean_text("\n\n".join([p for p in text_parts if p]))
        if not content.strip():
            content = f"Image: {path.name}"
        return [Document(content=content, source=str(path), doc_type="photo", title=path.name, metadata={"ocr": bool(ocr_text), "exif": exif_info[:300]})]
