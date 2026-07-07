"""
Stage 4: Same RAG chatbot as Stage 3, but with a web chat interface.

Run with:
    streamlit run stage4_web_app.py

(NOT with plain `python` — Streamlit apps must be launched with the
`streamlit run` command so it can start the local web server.)
"""

import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq

API_KEY = "gsk_your_real_key_here"
TOP_K = 2                     # how many chunks to retrieve per question


# @st.cache_resource means: load this ONCE and reuse it,
# instead of reloading the model/database on every single message.
@st.cache_resource
def load_pipeline():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection("my_documents")
    groq_client = Groq(api_key=API_KEY)
    return embedder, collection, groq_client


embedder, collection, groq_client = load_pipeline()


def retrieve(question, top_k=TOP_K):
    query_embedding = embedder.encode([question]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    return results["documents"][0]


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


# ---- Web page layout starts here ----

st.title("📄 My Document Chatbot")
st.caption("Ask questions about your uploaded PDF. Answers are grounded in its content.")

# st.session_state keeps the chat history visible across messages
# (this is just for DISPLAY - each answer is still generated fresh, see note below)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show all previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Chat input box at the bottom of the page
user_question = st.chat_input("Ask a question about your document...")

if user_question:
    # Show the user's message immediately
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.write(user_question)

    # Get and show the bot's answer
    with st.chat_message("assistant"):
        with st.spinner("Searching document..."):
            answer = ask(user_question)
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})