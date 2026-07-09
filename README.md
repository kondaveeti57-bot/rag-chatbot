# RAG Chatbot (Indian Penal Code Edition)

A chatbot that answers questions about a document (currently the Indian Penal Code)
using RAG (Retrieval-Augmented Generation).

## How it works

1. The source PDF is split into chunks based on legal section numbers
2. Each chunk is converted into a vector using a local embedding model (`sentence-transformers`)
3. Vectors are stored in a local vector database (`Chroma`)
4. When a question is asked, the most relevant chunks are retrieved and sent
   to a free LLM (Groq, running Llama 3.1) along with the question
5. The model answers using only the retrieved context, with automatic section citations

## Tech stack

- Python
- Groq API (free LLM inference)
- sentence-transformers (local embeddings, no API needed)
- ChromaDB (local vector database)
- Streamlit (web UI)

## Setup

1. Install dependencies:
   ```
   pip install groq pypdf sentence-transformers chromadb streamlit python-dotenv
   ```
2. Create a `.env` file in the project root with your free Groq API key:
   ```
   GROQ_API_KEY=your_key_here
   ```
3. Build the vector index (run once):
   ```
   python stage5_build_index_v2.py
   ```
4. Run the chatbot:
   ```
   streamlit run stage7_web_app_v3.py
   ```

## Project structure

- `stage5_build_index_v2.py` — reads the PDF, chunks it by section, builds the vector index
- `stage7_web_app_v3.py` — the web chatbot: retrieval, citations, conversation memory
- Earlier `stageN_*.py` files are earlier learning iterations, kept for reference