# AskMyDocs

AskMyDocs is an AI-powered document assistant that allows users to upload multiple PDF files and ask questions in natural language. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant content from uploaded documents and generate accurate responses locally.

Built with Python, Streamlit, LangChain, FAISS, and Ollama, AskMyDocs provides a fast, private, and interactive way to search, understand, and chat with documents.

## Features

* Upload multiple PDF files
* Ask questions in natural language
* Semantic search across uploaded documents
* AI-generated responses based on document context
* Local model support using Ollama 🦙
* Simple and interactive web interface

## Tech Stack

* Python
* Streamlit
* LangChain
* FAISS
* Sentence Transformers
* Ollama 🦙
* Mistral Model

## Project Structure

```text id="y0mzqf"
AskMyDocs/
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── test_ollama.py
├── data/
│   └── pdfs/
│       └── .gitkeep
```

## Installation

Clone the repository:

```bash id="2w9p2e"
git clone https://github.com/Sowjun/AskMyDocs.git
cd AskMyDocs
```

Install dependencies:

```bash id="d1mbw9"
pip install -r requirements.txt
```

Install Ollama and download the model:

```bash id="6sn1z7"
ollama pull mistral
```

Run the application:

```bash id="h2n5re"
streamlit run app.py
```

## How It Works

1. Upload one or more PDF files
2. Documents are split into chunks
3. Embeddings are created using Sentence Transformers
4. FAISS stores vectors for semantic retrieval
5. Ollama generates answers using retrieved context

## Future Improvements

* Source citations in responses
* Chat history memory
* Support for DOCX / TXT files
* Better ranking and retrieval accuracy
* Cloud deployment
