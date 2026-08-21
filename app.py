"""
Stage 7: Adds three things on top of Stage 6:
1. Conversation memory - the bot remembers earlier turns in THIS session
2. Automatic citations - shows which IPC section(s) an answer came from
3. Secure API key loading from a .env file (not hardcoded in this script)

Run with:
    streamlit run stage7_web_app_v3.py

Requires:
    pip install python-dotenv
(everything else you've already installed in earlier stages)
"""

import os
import re
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq

load_dotenv()  # reads the .env file sitting next to this script
API_KEY = os.environ.get("GROQ_API_KEY")

TOP_K = 2
MAX_HISTORY_TURNS = 4   # how many past exchanges to remember


@st.cache_resource
def load_pipeline():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path="./chroma_db_v2")
    collection = client.get_collection("my_documents")
    groq_client = Groq(api_key=API_KEY)
    return embedder, collection, groq_client


embedder, collection, groq_client = load_pipeline()


def retrieve(question, top_k=TOP_K):
    query_embedding = embedder.encode([question]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    return results["documents"][0]


def extract_section_numbers(chunks):
    # Each chunk starts with something like "302." or "171A." - pull that out
    sections = []
    for chunk in chunks:
        match = re.match(r"\s*(\d{1,3}[A-Z]?)\.", chunk)
        if match:
            sections.append(match.group(1))
    return sections


def build_context_message(question, chunks):
    context = "\n\n---\n\n".join(chunks)
    return f"""Answer the question using ONLY the context below. Refer to section
numbers where relevant. If the answer isn't in the context, say
"I don't know based on the provided document."

Context:
{context}

Question: {question}
Answer:"""


def ask(question, history):
    chunks = retrieve(question)
    sections = extract_section_numbers(chunks)
    context_message = build_context_message(question, chunks)

    # Build the full message list: system instructions + past turns + new question
    messages = [
        {"role": "system", "content": "You are a helpful assistant answering questions about a legal document."}
    ]
    # Include recent past turns so follow-up questions make sense
    for turn in history[-MAX_HISTORY_TURNS:]:
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({"role": "assistant", "content": turn["answer"]})

    messages.append({"role": "user", "content": context_message})

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
    )
    answer = response.choices[0].message.content
    return answer, chunks, sections


st.title("📄 My Document Chatbot (v3)")
st.caption("Now with memory of this conversation, and automatic section citations.")

if "messages" not in st.session_state:
    st.session_state.messages = []   # for display
if "history" not in st.session_state:
    st.session_state.history = []    # for feeding back into the model

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("sections"):
            st.caption(f"📖 Based on Section(s): {', '.join(message['sections'])}")

user_question = st.chat_input("Ask a question about your document...")

if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.write(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, chunks, sections = ask(user_question, st.session_state.history)
        st.write(answer)
        if sections:
            st.caption(f"📖 Based on Section(s): {', '.join(sections)}")
        with st.expander("View retrieved chunks"):
            for i, chunk in enumerate(chunks, 1):
                st.text(f"--- Chunk {i} ---\n{chunk}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sections": sections}
    )
    st.session_state.history.append({"question": user_question, "answer": answer})