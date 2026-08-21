"""
Stage 3: The RAG chatbot.
Run this AFTER stage2_build_index.py has created ./chroma_db

Flow per question:
1. Embed the user's question (same model as indexing)
2. Search Chroma for the most relevant stored chunks
3. Stuff those chunks into the prompt as "context"
4. Ask the free Groq model to answer using only that context
"""

from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq

API_KEY = "gsk_your_real_key_here"
TOP_K = 2                 # how many chunks to retrieve per question

embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("my_documents")
groq_client = Groq(api_key=API_KEY)


def retrieve(question, top_k=TOP_K):
    query_embedding = embedder.encode([question]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    return results["documents"][0]   # list of chunk texts


def build_prompt(question, chunks):
    context = "\n\n---\n\n".join(chunks)
    return f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't know based on the provided document."

Context:
{context}

Question: {question}
Answer:"""


def ask(question):
    chunks = retrieve(question)
    prompt = build_prompt(question, chunks)

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def main():
    print("RAG chatbot ready. Type 'quit' to exit.\n")
    while True:
        question = input("You: ")
        if question.lower() == "quit":
            break
        answer = ask(question)
        print(f"\nBot: {answer}\n")


if __name__ == "__main__":
    main()