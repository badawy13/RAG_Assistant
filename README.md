# RAG_Assistant
RAG Code Assistant / Documentation QA
A professional-grade Retrieval-Augmented Generation (RAG) system designed to ingest, process, and query documentation effectively. This tool allows users to interact with large technical document sets (PDFs, Markdown, Text) using LLMs, ensuring accurate, context-aware answers with verifiable source attribution.
🚀 Features
Hybrid Ingestion: Automatically processes document directories (PDF/Markdown/TXT).
Intelligent Chunking: Uses recursive character splitting to optimize context retrieval.
Vector Search: Powered by ChromaDB/FAISS for high-speed semantic search.
Context-Aware Generation: Leverages OpenAI models (or local LLMs) for precise QA.
Source Attribution: Provides clear references to the documents used for each answer.
Production-Ready: Includes error handling, environment security, and logging.
Evaluation Module: Built-in framework for measuring retrieval accuracy, faithfulness, and latency.
🛠 Tech Stack
Language: Python
Framework: LangChain, Streamlit
Vector Database: ChromaDB
LLM/Embeddings: OpenAI API
Deployment: Docker (Containerized)
Security: .env secret management