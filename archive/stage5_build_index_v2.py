"""
Stage 5: Improved indexing - chunk by SECTION instead of by word count.

Why this is better for a legal document:
The old approach (stage2) cut text every 400 words, which could slice
a section's definition in half. This version splits on section number
patterns (e.g. "302. Punishment for murder.—...") so each chunk is one
complete, self-contained legal section - much better for retrieval.
"""

import re
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

PDF_PATH = "ipc_act.pdf"
MIN_WORDS = 8   # drop tiny fragments (like table-of-contents lines with no body)


def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"
    return full_text


def chunk_by_section(text, min_words=MIN_WORDS):
    # Split right before each section number like "302." or "171A." at the
    # start of a line. The (?=...) is a "lookahead" - it splits BEFORE the
    # match without consuming/removing the section number itself.
    pattern = re.compile(r"(?=\n\s*\d{1,3}[A-Z]?\.\s)")
    raw_parts = pattern.split(text)

    chunks = [p.strip() for p in raw_parts if len(p.split()) > min_words]
    return chunks


def main():
    print("Reading PDF...")
    text = extract_text(PDF_PATH)

    print("Chunking by section...")
    chunks = chunk_by_section(text)
    print(f"Created {len(chunks)} section-based chunks.")

    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    print("Embedding chunks...")
    embeddings = embedder.encode(chunks, show_progress_bar=True).tolist()

    print("Storing in Chroma...")
    client = chromadb.PersistentClient(path="./chroma_db_v2")  # new folder, keeps old one intact
    collection = client.get_or_create_collection("my_documents")

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks, embeddings=embeddings)

    print(f"Done. {len(chunks)} chunks stored in ./chroma_db_v2")


if __name__ == "__main__":
    main()