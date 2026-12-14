"""Splits documents into chunks. Each chunk keeps its own text and a copy of the document's metadata."""
from dataclasses import dataclass

from rag.loader import Doc


@dataclass
class Chunk:
    id: str            # "<doc id>#<number>", e.g. "of-210-city#2"
    doc_id: str
    text: str          # the original text, exactly as it will be shown to the model
    meta: dict


def chunk_fixed(doc: Doc, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """Baseline: cut every `size` characters, with `overlap` characters repeated between neighbours."""
    chunks = []
    step = size - overlap
    for start in range(0, max(len(doc.text), 1), step):
        piece = doc.text[start:start + size]
        if piece.strip():
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, dict(doc.meta)))
        if start + size >= len(doc.text):
            break
    return chunks


def chunk_by_headings(doc: Doc) -> list[Chunk]:

    chunks = []       # רשימת הקטעים הסופיים
    title = ""        # הכותרת הראשית של המסמך
    section = ""      # כותרת הסעיף הנוכחי
    lines = []        # שורות התוכן של הסעיף הנוכחי

    def save_chunk():  # פונקציית עזר לשמירת קטע

        body = "\n".join(lines).strip()  # חיבור השורות למחרוזת

        if not body:  # אם אין תוכן, לא ניצור קטע
            return

        path = title  # הכותרת הראשית

        if section:  # אם קיימת כותרת משנה
            path = f"{title} › {section}"

        text = path + "\n" + body  # הכותרות ותוכן הסעיף

        meta = dict(doc.meta)  # העתקת המטא-דאטה
        meta["section"] = section  # הוספת כותרת הסעיף

        chunks.append(Chunk(       # יצירת קטע והוספתו לרשימה
            f"{doc.id}#{len(chunks)}",  # מזהה ייחודי לקטע
            doc.id,                    # מזהה המסמך
            text,                      # תוכן הקטע
            meta                       # המטא-דאטה
        ))

    for line in doc.text.splitlines():  # מעבר על כל השורות

        if line.startswith("# "):       # זיהוי כותרת ראשית
            title = line[2:].strip()    # שמירת הכותרת
            continue                   # מעבר לשורה הבאה

        if line.startswith("## "):      # זיהוי כותרת משנה
            save_chunk()               # שמירת הסעיף הקודם
            lines = []                 # איפוס רשימת השורות
            section = line[3:].strip() # שמירת הכותרת החדשה
            continue                   # מעבר לשורה הבאה

        lines.append(line)             # צירוף שורת תוכן לסעיף

    save_chunk()  # שמירת הסעיף האחרון

    return chunks  # החזרת כל הקטעים)
