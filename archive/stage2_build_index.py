"""
Stage 2: Build your knowledge base.
Run this ONCE (or whenever your source PDF changes).

What this does:
1. Reads text out of your PDF
2. Splits it into small overlapping chunks
3. Turns each chunk into a vector (embedding) using a free local model
4. Stores everything in a local vector database (Chroma)
"""

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

PDF_PATH = "ipc_act.pdf"        # put your PDF in the same folder as this script
CHUNK_SIZE = 400                # words per chunk
CHUNK_OVERLAP = 50              # words shared between consecutive chunks


def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"
    return full_text


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def main():
    print("Reading PDF...")
    text = extract_text(PDF_PATH)

    print("Chunking text...")
    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks.")

    print("Loading embedding model (downloads once, then cached)...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")  # free, runs locally, ~80MB

    print("Embedding chunks...")
    embeddings = embedder.encode(chunks, show_progress_bar=True).tolist()

    print("Storing in Chroma...")
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection("my_documents")

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks, embeddings=embeddings)

    print(f"Done. {len(chunks)} chunks stored in ./chroma_db")


if __name__ == "__main__":
    main()