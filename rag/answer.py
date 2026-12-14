"""Answers a question from the retrieved chunks, as a Pydantic object with citations."""
from pydantic import BaseModel, Field

from rag.chunking import Chunk

MODEL = "gpt-4.1-mini"

SYSTEM = """אתה עונה על שאלות של לקוחות חברת הרכב "אופק רכב".
ענה רק על סמך הקטעים שבתוך <chunk>. אל תשתמש בידע כללי.
לכל טענה בתשובה, הוסף ציטוט: מזהה הקטע וציטוט מדויק מתוכו, מילה במילה.
אם הקטעים לא מספיקים כדי לענות, החזר insufficient_context=true, בלי ציטוטים.
ענה בעברית, במשפטים קצרים."""


class Citation(BaseModel):
    chunk_id: str = Field(description="The chunk id, exactly as it appears in <chunk id=...>")
    quote: str = Field(description="An exact quote from that chunk, word for word")


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    insufficient_context: bool


def build_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f'<chunk id="{c.id}">\n{c.text}\n</chunk>' for c in chunks)


def ask(question: str, chunks: list[Chunk], client=None) -> tuple[Answer, object]:

    if client is None:
        from openai import OpenAI
        client = OpenAI()

    response = client.responses.parse(
        model=MODEL,
        max_output_tokens=4000,
        instructions=SYSTEM,
        input=f"{build_context(chunks)}\n\nשאלה: {question}",
        text_format=Answer,
    )

    return response.output_parsed, response.usage
    
def verify_citations(answer: Answer, chunks: list[Chunk]) -> list[Citation]:

    bad_citations = []  # רשימת הציטוטים השגויים

    chunk_map = {chunk.id: chunk.text for chunk in chunks}
    # יצירת מילון של מזהה קטע והתוכן שלו

    for citation in answer.citations:
        # מעבר על כל הציטוטים שהמודל החזיר

        if citation.chunk_id not in chunk_map:
            # בדיקה האם הקטע בכלל נשלח למודל

            bad_citations.append(citation)
            continue

        text = chunk_map[citation.chunk_id]
        # שליפת תוכן הקטע המקורי

        text = " ".join(text.split())
        # איחוד רווחים וירידות שורה בטקסט

        quote = " ".join(citation.quote.split())
        # איחוד רווחים וירידות שורה בציטוט

        if not quote or quote not in text:
            # בדיקה האם הציטוט ריק או אינו מופיע בטקסט

            bad_citations.append(citation)

    return bad_citations
    # החזרת כל הציטוטים השגויים