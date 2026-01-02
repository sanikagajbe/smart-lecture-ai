# 🎓 Smart Lecture AI: Semantic Search & Summarization
A RAG-based (Retrieval-Augmented Generation) tool that allows students to search and summarize lecture PDFs using AI.

## 🚀 Features
- **Semantic Search:** Finds concepts, not just keywords, using Vector Embeddings.
- **AI Summarization:** Generates human-like answers based on document context.
- **Fast Retrieval:** Uses FAISS for sub-second similarity search.

## 🛠️ Tech Stack
- **Python** & **Streamlit** (Frontend)
- **Sentence-Transformers** (Embeddings: `all-MiniLM-L6-v2`)
- **FAISS** (Vector Database)
- **BART** (Summarization Model)