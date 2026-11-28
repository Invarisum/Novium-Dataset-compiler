from pathlib import Path
import logging, subprocess, json, shutil
from .base import BaseLoader, Document
from ..utils.helpers import clean_text

logger = logging.getLogger("rag_engine")

class VideoLoader(BaseLoader):
    supported_exts = {".mp4",".mkv",".avi",".mov",".webm",".mp3",".wav",".m4a",".flac",".ogg",".aac",".wma"}
    def load(self, path: Path):
        text_parts=[]
        meta={}
        # ffprobe metadata
        try:
            if shutil.which("ffprobe"):
                r = subprocess.run(["ffprobe","-v","quiet","-print_format","json","-show_format","-show_streams", str(path)], capture_output=True, text=True, timeout=10)
                if r.returncode==0:
                    j=json.loads(r.stdout)
                    fmt=j.get("format",{})
                    duration=fmt.get("duration","?")
                    bit_rate=fmt.get("bit_rate","")
                    meta.update({"duration": str(duration)[:10], "bit_rate": str(bit_rate)[:10]})
                    text_parts.append(f"[Media] {path.name} | duration={duration}s size={path.stat().st_size/1024/1024:.1f}MB")
                else:
                    text_parts.append(f"[Media] {path.name} | {path.stat().st_size/1024/1024:.1f}MB")
            else:
                text_parts.append(f"[Media] {path.name} | {path.stat().st_size/1024/1024:.1f}MB")
        except Exception as e:
            text_parts.append(f"[Media] {path.name} | {path.stat().st_size/1024/1024:.1f}MB")
            logger.debug(f"ffprobe {path.name}: {e}")
        # transcription
        transcript=""
        try:
            from faster_whisper import WhisperModel
            # lazy load tiny for speed, CPU int8
            model = WhisperModel("tiny", device="cpu", compute_type="int8")
            segments, info = model.transcribe(str(path), beam_size=5, vad_filter=True)
            transcript = " ".join([s.text for s in segments])
            transcript = clean_text(transcript)
            if transcript:
                text_parts.insert(0, f"[Transcript lang={info.language} prob={getattr(info,'language_probability',0):.2f}]\n{transcript}")
                meta.update({"language": info.language, "transcribed": True})
            else:
                text_parts.insert(0, "[Transcript empty]")
        except ImportError:
            text_parts.insert(0, "[No transcription] pip install faster-whisper + ffmpeg for transcript")
        except Exception as e:
            logger.debug(f"whisper {path.name}: {e}")
            text_parts.insert(0, f"[Transcription failed: {e}]")
        content = clean_text("\n\n".join(text_parts))
        if not content:
            content = f"Video/Audio: {path.name}"
        return [Document(content=content, source=str(path), doc_type="video", title=path.name, metadata=meta)]
