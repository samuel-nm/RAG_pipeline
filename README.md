# Local RAG System with Evaluation

A Retrieval-Augmented Generation (RAG) system built with **LangChain** and **Ollama** for local LLM inference. It uses **Chroma** as the vector database, **uv** for fast Python dependency management, and **Ragas** to evaluate the quality of the generated responses.

## Features
* **Local Processing**: Runs entirely on your machine using Ollama.
* **Vector Storage**: Stores and retrieves document embeddings using Chroma.
* **Evaluation Pipeline**: Measures answer relevance and faithfulness using Ragas.
* **Fast Setup**: Managed by `uv` for instant environment creation.

## Prerequisites
1. Install [uv](https://github.com) (Python package installer).
2. Install [Ollama](https://ollama.com) and pull your preferred model:
   ```bash
   ollama pull llama3
   ```

## Setup Instructions

1. Clone the repository and navigate into it:
   ```bash
   git clone <your-repo-url>
   cd local-rag-system
   ```

2. Create a virtual environment and install dependencies using `uv`:
   ```bash
   uv venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   uv pip install langchain langchain-community ollama ragas chromadb langchain-chroma
   ```

3. Configure your environment variables (if using OpenAI for Ragas evaluation):
   ```bash
   cp .env.example .env
   # Open .env and add your OPENAI_API_KEY as the MODEL_HOST
   ```

## How to Run

### 1. Ingest Data & Query
Place your source text documents in the `data/` directory, then run the RAG pipeline:
```bash
python main.py
```

### 2. Run Evaluations
To evaluate the generation quality (Faithfulness, Answer Relevance, Context Precision) using Ragas:
```bash
python evaluate.py
```

## Project Structure
* `main.py` - Loads data, generates embeddings, stores them in Chroma, and queries the LLM.
* `evaluate.py` - Evaluates the system outputs using Ragas metrics.
* `data/` - Directory for input documents (PDFs, TXT, etc.).
