import streamlit as st
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import faiss
import numpy as np

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Smart Lecture AI", page_icon="🎓", layout="wide")

# --- MODEL LOADING (Cached) ---
@st.cache_resource
def load_models():
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    return embed_model, summarizer

model, summarizer = load_models()

# --- SIDEBAR: SETTINGS & UPLOAD ---
with st.sidebar:
    st.title("⚙️ Settings")
    uploaded_file = st.file_uploader("Upload Lecture (PDF)", type="pdf")
    
    st.divider()
    st.info("This AI uses RAG (Retrieval-Augmented Generation) to answer questions based on your specific document.")
    
    # Optional: Let user adjust chunk size
    chunk_size = st.slider("Chunk Size", 500, 1500, 1000)
    st.caption("Larger chunks provide more context but may be slower.")

# --- MAIN AREA ---
st.title("🎓 Smart Lecture Semantic Search")
st.markdown("---")

if uploaded_file is not None:
    # 1. Extraction & Chunking
    with st.status("🚀 Analyzing Document...", expanded=False) as status:
        st.write("Extracting text...")
        with pdfplumber.open(uploaded_file) as pdf:
            all_text = " ".join(page.extract_text() for page in pdf.pages)
        
        st.write("Slicing into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=200)
        chunks = text_splitter.split_text(all_text)
        
        st.write("Generating Vector Embeddings...")
        embeddings = model.encode(chunks)
        
        # 2. Build FAISS Index
        embeddings_np = np.array(embeddings).astype('float32')
        index = faiss.IndexFlatL2(embeddings_np.shape[1])
        index.add(embeddings_np)
        
        status.update(label="Document Ready!", state="complete", expanded=False)

    # 3. Search Interface
    query = st.chat_input("Ask a question about your lecture...")

    if query:
        with st.chat_message("user"):
            st.write(query)

        with st.chat_message("assistant"):
            # Search
            query_vector = model.encode([query]).astype('float32')
            D, I = index.search(query_vector, k=2)
            context = " ".join([chunks[idx] for idx in I[0]])
            
            # Summarize
            with st.spinner("Thinking..."):
                summary = summarizer(context, max_length=150, min_length=40, do_sample=False)
                st.write(summary[0]['summary_text'])
            
            # Expandable sources
            with st.expander("View Source Chunks"):
                for idx in I[0]:
                    st.caption(f"...{chunks[idx]}...")
else:
    st.warning("Please upload a PDF in the sidebar to get started.")