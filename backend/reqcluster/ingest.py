"""Upload ingest boundary: bytes -> cleaned, deduplicated RequirementIn rows."""
import csv
import io
import re
import zipfile
from dataclasses import dataclass, field

import openpyxl

from .domain import RequirementIn
from .errors import Invalid, TooLarge

MAX_TEXT_CHARS = 10_000
MAX_XLSX_UNZIPPED = 200 * 1024 * 1024
MIN_TEXT_CHARS = 6  # legacy rule: text length > 5
ID_NAMES = ["id", "req_id", "requirement_id", "req id", "identifier"]
TEXT_NAMES = ["text", "requirement", "description", "requirement text", "req text", "content", "shall"]
_TAGS = re.compile(
    r"</?(?:p|br|div|span|b|i|u|em|strong|li|ul|ol|font|a|sup|sub|td|tr|th|table|h[1-6])(?:\s+[\w:-]+\s*=[^<>]*|\s*)/?>",  # attributes need "=": "<a and b>" is text
    re.IGNORECASE,
)
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")  # C0 + DEL + C1 controls
_WS = re.compile(r"\s+")


@dataclass
class IngestResult:
    requirements: list[RequirementIn]
    stats: dict
    warnings: list[str] = field(default_factory=list)


def read_capped(fileobj, max_bytes: int) -> bytes:
    buf = bytearray()
    while chunk := fileobj.read(1024 * 1024):
        buf += chunk
        if len(buf) > max_bytes:
            raise TooLarge(f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit.")
    return bytes(buf)


def _cell(value) -> str:
    """Ids, header names and attribute values: no control bytes (NUL breaks Postgres text)."""
    return _WS.sub(" ", _CTRL.sub("", str(value))).strip()


def _clean(text: str) -> str:
    text = _CTRL.sub("", _TAGS.sub(" ", text))
    text = _WS.sub(" ", text).strip()
    if len(text) > 1 and text[0] in "\"'" and text[-1] == text[0] and text[0] not in text[1:-1]:
        text = text[1:-1].strip()
    return text


def _read_csv(data: bytes) -> list[list[str]]:
    encs = ("utf-16",) if data[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252", "latin-1")
    for enc in encs:
        try:
            s = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:  # latin-1 never fails; defensive
        raise Invalid("Could not decode the CSV file. Save it as UTF-8.")
    try:
        delim = csv.Sniffer().sniff(s[:65536], delimiters=",;\t|").delimiter
    except csv.Error:
        delim = ","
    rows = [r for r in csv.reader(io.StringIO(s, newline=""), delimiter=delim) if r]
    if not rows:
        raise ValueError("no header")
    if len(rows[0]) == 1:  # one column: commas belong to the text, never split
        rows = [r for r in csv.reader(io.StringIO(s, newline=""), delimiter="\x1f") if r]
    return rows


def _read_xlsx(data: bytes, uncached: list) -> list[list[str]]:
    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    wf = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=False)
    try:
        raw = list(wb.worksheets[0].iter_rows(values_only=True))
        rows = [["" if c is None else str(c) for c in r] for r in raw]
        for r, f in zip(raw, wf.worksheets[0].iter_rows(values_only=True), strict=False):
            uncached.extend(1 for c, v in zip(r, f, strict=False) if c is None and isinstance(v, str) and v.startswith("="))
    finally:
        wb.close()
        wf.close()
    if not rows:
        raise ValueError("no header")
    return rows


def parse(data: bytes, filename: str, max_rows: int = 50000) -> IngestResult:
    if not data:
        raise Invalid("The uploaded file is empty.")
    name = (filename or "").lower()
    if name.endswith(".xls"):
        if not data.startswith(b"PK"):
            raise Invalid("Legacy .xls is not supported; save the file as .xlsx.")
        kind = "xlsx"
    elif name.endswith(".xlsx"):
        kind = "xlsx"
    elif name.endswith(".csv"):
        kind = "csv"
    else:
        raise Invalid("Unsupported file type. Allowed: .csv, .xlsx.")

    if kind == "xlsx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                total = sum(i.file_size for i in z.infolist())
        except zipfile.BadZipFile:
            raise Invalid("Could not read the XLSX file; it may be corrupt or malformed.") from None
        if total > MAX_XLSX_UNZIPPED:
            raise TooLarge("The spreadsheet expands to more than 200 MB; split it into smaller files.")

    uncached: list = []
    try:
        table = _read_xlsx(data, uncached) if kind == "xlsx" else _read_csv(data)
    except Invalid:
        raise
    except Exception:
        raise Invalid(f"Could not read the {kind.upper()} file; it may be corrupt or malformed.") from None

    header, body = table[0], table[1:]
    width = len(header)
    cols = {str(c).replace("\ufeff", "").strip().lower(): i for i, c in enumerate(header)}
    text_col = next((cols[n] for n in TEXT_NAMES if n in cols), None)
    if text_col is None:
        raise Invalid(
            f"No requirement text column found. Columns found: {', '.join(map(str, header)) or 'none'}. "
            f"Name one of: {', '.join(TEXT_NAMES[:4])}."
        )
    bad = 0
    fixed = []
    for r in body:
        if len(r) > width:
            if text_col == width - 1:  # unquoted commas in the last column belong to the text
                r = r[:width - 1] + [",".join(r[width - 1:])]
            else:
                bad += 1
                continue
        fixed.append(r + [""] * (width - len(r)))
    body = fixed
    id_col = next((cols[n] for n in ID_NAMES if n in cols), None)
    extra = {i: _cell(str(c).replace("\ufeff", "")) for i, c in enumerate(header) if i not in (text_col, id_col)}
    extra = {i: n for i, n in extra.items() if n}

    stats = {"rows_read": len(body), "rows_kept": 0, "duplicates": 0, "empty_dropped": 0,
             "truncated": 0, "bad_lines": bad}
    warnings: list[str] = []
    if bad:
        warnings.append(f"Skipped {bad} malformed line(s).")
    if uncached:
        warnings.append(f"{len(uncached)} formula cell(s) have no cached value and were read as empty; open and save the file in Excel first.")
    short_ids: list[str] = []
    dup_ids: list[str] = []

    seen_text: set[str] = set()
    seen_ids: dict[str, int] = {}
    used_ids: set[str] = set()
    out: list[RequirementIn] = []
    for line, row in enumerate(body, 1):
        raw_id = row[id_col] if id_col is not None else ""
        raw = row[text_col]
        ex = {i: row[i] for i in extra}
        text = _clean(str(raw))
        label = _cell(raw_id) or f"row {line}"
        if len(text) < MIN_TEXT_CHARS:
            stats["empty_dropped"] += 1
            short_ids.append(label)
            continue
        truncated = len(text) > MAX_TEXT_CHARS
        text = text[:MAX_TEXT_CHARS]  # before the dedupe key: stored texts must be unique
        key = text.casefold()
        if key in seen_text:
            stats["duplicates"] += 1
            dup_ids.append(label)
            continue
        seen_text.add(key)
        stats["truncated"] += truncated
        if len(out) >= max_rows:
            raise TooLarge(f"Too many requirements; the limit is {max_rows} rows.")
        ordinal = len(out) + 1
        rid = _cell(raw_id) or f"REQ-{ordinal:05d}"
        n = seen_ids.get(rid, 0)
        cand = rid
        while cand in used_ids:
            n += 1
            cand = f"{rid}-{n + 1}"
        seen_ids[rid] = n
        used_ids.add(cand)
        attrs = {extra[c]: v for c, v in ((c, _cell(v)) for c, v in ex.items()) if v}
        out.append(RequirementIn(req_id=cand, text=text, ordinal=ordinal, attributes=attrs))

    if not out:
        raise Invalid("No requirements found in the file (all rows were empty).")
    stats["rows_kept"] = len(out)
    for ids, what in ((short_ids, "empty or too short (under 6 characters)"), (dup_ids, "duplicate text")):
        if ids:
            ex = ", ".join(ids[:5]) + (", ..." if len(ids) > 5 else "")
            warnings.append(f"Dropped {len(ids)} {what} row(s), e.g. {ex}.")
    if stats["truncated"]:
        warnings.append(f"{stats['truncated']} text(s) were truncated to {MAX_TEXT_CHARS} characters.")
    if len(out) < 5:
        warnings.append("Fewer than 5 requirements; clustering results will be limited.")
    return IngestResult(out, stats, warnings)
