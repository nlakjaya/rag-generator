# RAG Generator

An agentic, dynamic Retrieval-Augmented Generation (RAG) platform that accepts runtime document uploads, extracts semantic context via vector search, and generates grounded answers. Built with a loosely coupled architecture supporting both **OpenAI** and local **Ollama** backends without code modifications.

---

## Key Features

* **Dynamic Ingestion:** Upload and parse `.pdf` or `.txt` documents at runtime with zero pre-configuration.
* Seamlessly switch between **OpenAI** (`gpt-4o-mini`) and **Ollama** (`llama3.2`, `nomic-embed-text`) via an OpenAI-compatible client adapter.
* **In-Memory Vector Search:** Lightweight, fast cosine similarity retrieval using NumPy—eliminating external vector database overhead for standard dynamic documents.
* **Grounded Responses:** Enforces strict system-level context retrieval to minimize hallucinations and provides citation transparency.
* **Containerized:** Dockerized deployment ready for single-command execution.

---

## Tech Stack

* **Language & UI:** Python 3.11, Streamlit
* **Document Parsing:** PyPDF
* **Vector Computations:** NumPy
* **LLM Integration:** OpenAI Python SDK (compatible with standard OpenAI REST APIs and Ollama endpoints)
* **Containerization:** Docker

---

## Prerequisites

* [Docker](https://www.docker.com/) installed on your machine **OR** Python 3.11+.
* An **OpenAI API Key** OR a running **Ollama** instance locally (`http://localhost:11434`).

---

## Quick Start with Docker

1. **Build the Docker Image:**
   ```bash
   docker build -t rag-generator .
   ```

2. **Run the Container:**
   ```bash
   docker run -p 8501:8501 rag-generator
   ```

3. **Access the App:**
   Open your browser and navigate to http://localhost:8501


## Local Development Setup

1. **Clone the Repository:**
   ```bash
   git clone <your-repository-url>
   cd rag-generator
   ```

2. **Create a Virtual Environment & Install Dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Launch the Application:**
   ```bash
   streamlit run app.py
   ```

---

## Usage Guide

1. **Select Provider:** Choose OpenAI or Ollama in the left sidebar.
   * If OpenAI: Enter your API Key.
   * If Ollama: Ensure your local Ollama daemon is running at http://localhost:11434/v1 and models (llama3.2, nomic-embed-text) are pulled (ollama pull llama3.2).
2. **Upload Document:** Drag and drop a .pdf or .txt file and click Process Document.
3. **Ask Questions:** Use the chat interface to ask queries against the document. Expand the Retrieved Context Chunks toggle to view the raw retrieved text supporting the response.
