import re
from sentence_transformers import SentenceTransformer
import chromadb

embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=r"C:\Users\Megs\Gen-AI\chroma_db_v2")
collection = client.get_collection("my_documents")

def search_ipc_sections(query: str, top_k: int = 2) -> list[str]:
    """Hybrid search: try exact section-number match first, fall back to semantic search."""
    match = re.search(r"\bsection\s+(\d{1,3}[A-Z]?)\b", query, re.IGNORECASE)
    if match:
        section_num = match.group(1)
        all_docs = collection.get()["documents"]
        exact_matches = [d for d in all_docs if d.strip().startswith(f"{section_num}.")]
        if exact_matches:
            return exact_matches[:top_k]

    query_embedding = embedder.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    return results["documents"][0]

if __name__ == "__main__":
    chunks = search_ipc_sections("What is the punishment for theft?")
    print(f"Found {len(chunks)} chunks:\n")
    for c in chunks:
        print("---")
        print(c[:300])