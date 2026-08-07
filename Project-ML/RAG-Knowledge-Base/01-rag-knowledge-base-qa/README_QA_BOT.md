# QA Bot Web App - Build a QA Bot

Build a QA Bot leveraging LangChain and a Large Language Model (LLM) to answer questions based on content from loaded PDF documents.

## Course: IBM AI Applications with Python - Final Project

## Project Structure

```
01-rag-knowledge-base-qa/
├── pdf_loader.py       # Step 1: Document Loader (PyPDFLoader)
├── code_splitter.py    # Step 2: Text Splitter (RecursiveCharacterTextSplitter)
├── embedding.py         # Step 3: Embeddings (WatsonxEmbeddings)
├── vectordb.py         # Step 4: Vector Database (Chroma)
├── retriever.py         # Step 5: Retriever Function
├── qa_bot.py           # Step 6: Gradio Interface
├── screenshots/        # Screenshots of completed code
│   ├── pdf_loader.png
│   ├── code_splitter.png
│   ├── embedding.png
│   ├── vectordb.png
│   ├── retriever.png
│   └── qa_bot.png
└── requirements.txt     # Dependencies
```

## Requirements

Install dependencies:
```bash
pip install -r requirements.txt
```

## Steps

### Step 1: Document Loader
Using `PyPDFLoader` from `langchain_community` to load PDF files.

```python
from langchain_community.document_loaders import PyPDFLoader

def document_loader(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents
```

### Step 2: Text Splitter
Using `RecursiveCharacterTextSplitter` to split documents into chunks.

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

def text_splitter(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    return chunks
```

### Step 3: Embeddings
Using `WatsonxEmbeddings` from `langchain_ibm` to generate embeddings.

```python
from langchain_ibm import WatsonxEmbeddings

def watsonx_embedding():
    embeddings = WatsonxEmbeddings(
        model_id="ibm/slate-125m-english-rtrvr",
        url=watsonx_url,
        apikey=watsonx_api_key,
        project_id=project_id,
    )
    return embeddings
```

### Step 4: Vector Database
Using Chroma to store and index embeddings.

```python
from langchain.vectorstores import Chroma

def vector_database(chunks, embeddings):
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    vectorstore.persist()
    return vectorstore
```

### Step 5: Retriever
Creating a retriever using Chroma's similarity search.

```python
def retriever(file):
    documents = document_loader(file)
    chunks = text_splitter(documents)
    embeddings = watsonx_embedding()
    vectorstore = vector_database(chunks, embeddings)
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    return retriever
```

### Step 6: Gradio Interface
Setting up Gradio as the front-end interface.

```python
import gradio as gr

interface = gr.Interface(
    fn=retriever_qa,
    inputs=[
        gr.File(label="Upload PDF Document", file_types=[".pdf"]),
        gr.Textbox(label="Ask a question about the document"),
    ],
    outputs=gr.Textbox(label="Answer"),
    title="QA Bot - Document Question Answering",
)

interface.launch(share=True)
```

## Environment Variables

Set these environment variables before running:
```bash
export WATSONX_API_KEY="your-api-key"
export WATSONX_URL="https://us-south.ml.cloud.ibm.com"
export WATSONX_PROJECT_ID="your-project-id"
```

## Running the QA Bot

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set environment variables

3. Run the Gradio interface:
```bash
python qa_bot.py
```

4. Open the Gradio interface in your browser, upload a PDF, and ask questions!

## Example Query

Query: "What this paper is talking about?"

The QA bot will retrieve relevant chunks from the PDF and generate an answer using the LLM.

## Author

Fadil Iyad Rofid
