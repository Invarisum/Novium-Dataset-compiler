from pathlib import Path
import logging
from .base import BaseLoader, Document
from ..utils.helpers import clean_text

logger = logging.getLogger("rag_engine")

class XlsxLoader(BaseLoader):
    supported_exts = {".xlsx",".xls",".csv"}
    def load(self, path: Path):
        if path.suffix.lower()==".csv":
            return self._load_csv(path)
        try:
            import openpyxl
        except ImportError:
            raise ImportError("pip install openpyxl")
        try:
            wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
        except Exception as e:
            logger.warning(f"xlsx {path.name}: {e}")
            return []
        sheets=[]
        for ws in wb.worksheets:
            # skip empty sheets
            if ws.max_row <2 and ws.max_column<2:
                continue
            sheet_lines=[]
            for row in ws.iter_rows(values_only=True):
                # handle merged cells None, formula results
                vals=[]
                for c in row:
                    if c is None: continue
                    s=str(c).strip()
                    if s and s not in ("None",""): vals.append(s)
                if vals:
                    sheet_lines.append(" | ".join(vals))
                if len(sheet_lines) > 500:
                    sheet_lines.append("[truncated 500 rows]")
                    break
            if sheet_lines:
                header=f"## Sheet: {ws.title} ({len(sheet_lines)} rows)"
                chunk=header+"\n" + "\n".join(sheet_lines)
                sheets.append(chunk)
            if len(sheets) > 20:
                break
        wb.close()
        text=clean_text("\n\n".join(sheets))
        if not text:
            return []
        return [Document(content=text, source=str(path), doc_type="xlsx", title=path.name, metadata={"sheets": len(sheets)}, pages=sheets)]

    def _load_csv(self, path: Path):
        try:
            import csv
            rows=[]
            # sniff delimiter
            with open(path, encoding="utf-8", errors="ignore", newline="") as f:
                sample=f.read(2048); f.seek(0)
                try:
                    dialect=csv.Sniffer().sniff(sample, delimiters=",;\t|")
                except:
                    dialect=csv.excel
                reader=csv.reader(f, dialect)
                for i,r in enumerate(reader):
                    if i>800: rows.append("[truncated]"); break
                    vals=[c.strip() for c in r if str(c).strip()]
                    if vals: rows.append(" | ".join(vals))
            text=clean_text("\n".join(rows))
            if not text: return []
            return [Document(content=text, source=str(path), doc_type="xlsx", title=path.name, metadata={"rows": len(rows)})]
        except Exception as e:
            logger.warning(f"csv {path.name}: {e}")
            return []
