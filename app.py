import os
import streamlit as st
import numpy as np
from openai import OpenAI
import pypdf

st.set_page_config(page_title="RAG Generator", layout="wide")

# --- 1. LOOSELY COUPLED PROVIDER ADAPTER ---
@st.cache_resource
def get_client(provider: str, custom_base_url: str = None, api_key: str = None):
    """Dynamically connects to OpenAI or Ollama via OpenAI-compatible API client."""
    if provider == "Ollama":
        base_url = custom_base_url or "http://localhost:11434/v1"
        return OpenAI(base_url=base_url, api_key="ollama")
    else:
        return OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY", "dummy-key"))

# --- 2. VECTOR SEARCH (NUMPY) ---
def cosine_similarity(a, b):
    return np.dot(a, b.T) / (np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1))

def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# --- 3. STREAMLIT UI & SIDEBAR CONFIG ---
st.title("📄 RAG Generator")

with st.sidebar:
    st.header("1. Provider Configuration")
    provider = st.selectbox("LLM Provider", ["Ollama", "OpenAI"])
    
    if provider == "OpenAI":
        api_key = st.text_input("OpenAI API Key", type="password")
        embed_model = "text-embedding-3-small"
        llm_model = "gpt-4o-mini"
        client = get_client("OpenAI", api_key=api_key)
    else:
        base_url = st.text_input("Ollama Base URL", value="http://localhost:11434/v1")
        embed_model = st.text_input("Embedding Model", value="nomic-embed-text")
        llm_model = st.text_input("LLM Model", value="llama3.2")
        client = get_client("Ollama", custom_base_url=base_url)

# Initialize Session State
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None

# --- 4. DOCUMENT UPLOAD & INGESTION ---
uploaded_file = st.file_uploader("Upload a document (.pdf or .txt)", type=["pdf", "txt"])

if uploaded_file and st.button("Process Document"):
    with st.spinner("Extracting and Embedding..."):
        # Reset previous document state
        raw_text = ""
        if uploaded_file.type == "application/pdf":
            pdf_reader = pypdf.PdfReader(uploaded_file)
            for page in pdf_reader.pages:
                raw_text += page.extract_text() or ""
        else:
            raw_text = uploaded_file.read().decode("utf-8")
        
        # Chunking
        st.session_state.chunks = chunk_text(raw_text)
        
        # Get Embeddings via chosen provider
        emb_res = client.embeddings.create(input=st.session_state.chunks, model=embed_model)
        st.session_state.embeddings = np.array([e.embedding for e in emb_res.data])
        
        st.success(f"Indexed {len(st.session_state.chunks)} chunks dynamically!")

# --- 5. RAG QUERYING ---
query = st.chat_input("Ask a question about the document...")
if query:
    if not st.session_state.chunks:
        st.warning("Please upload and process a document first.")
    else:
        st.chat_message("user").write(query)
        with st.spinner("Generating answer..."):
            # Embed Query
            q_emb = client.embeddings.create(input=[query], model=embed_model).data[0].embedding
            
            # Compute Cosine Similarity & Retrieve Top 3
            sims = cosine_similarity(st.session_state.embeddings, np.array([q_emb])).flatten()
            top_indices = np.argsort(sims)[-3:][::-1]
            retrieved_context = "\n\n---\n\n".join([st.session_state.chunks[i] for i in top_indices])
            
            # Prompt Generation
            system_prompt = (
                "You are an assistant answering questions strictly based on the provided context.\n"
                f"Context:\n{retrieved_context}"
            )
            
            response = client.chat.completions.create(
                model=llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query}
                ],
                temperature=0.2
            )
            
            answer = response.choices[0].message.content
            st.chat_message("assistant").write(answer)
            with st.expander("Retrieved Context Chunks"):
                st.write(retrieved_context)
