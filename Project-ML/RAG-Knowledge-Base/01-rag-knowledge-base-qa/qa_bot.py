"""
Step 6: Gradio Interface - QA Bot
QA Bot using RAG (Retrieval-Augmented Generation)
"""

import gradio as gr
from langchain_classic.chains import RetrievalQA
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ibm import WatsonxEmbeddings
from langchain_community.vectorstores import Chroma


def get_llm():
    """
    Get the LLM model for question answering.
    Using Ollama as local LLM backend.
    """
    llm = ChatOllama(
        model="llama3.2:3b",
        base_url="http://localhost:11434",
        temperature=0.1,
    )
    return llm


def watsonx_embedding():
    """Generate embeddings using WatsonxEmbeddings."""
    import os
    from langchain_ibm import WatsonxEmbeddings
    
    watsonx_api_key = os.getenv("WATSONX_API_KEY", "your-api-key")
    watsonx_url = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
    project_id = os.getenv("WATSONX_PROJECT_ID", "your-project-id")
    
    embeddings = WatsonxEmbeddings(
        model_id="ibm/slate-125m-english-rtrvr",
        url=watsonx_url,
        apikey=watsonx_api_key,
        project_id=project_id,
    )
    return embeddings


def retriever(file):
    """Load, split, embed documents into a retriever."""
    loader = PyPDFLoader(file)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )
    chunks = text_splitter.split_documents(documents)
    
    embeddings = watsonx_embedding()
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )


def retriever_qa(file, query):
    """
    Perform question-answering over documents using RAG.
    
    Args:
        file: Path to uploaded PDF file
        query: User's question
    
    Returns:
        Answer from the QA chain
    """
    # Get the retriever
    qa_retriever = retriever(file)
    
    # Get the LLM
    llm = get_llm()
    
    # Create RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=qa_retriever,
        return_source_documents=True,
    )
    
    # Run the query
    result = qa_chain.invoke({"query": query})
    
    return result["result"]


# Create Gradio interface
interface = gr.Interface(
    fn=retriever_qa,
    inputs=[
        gr.File(label="Upload PDF Document", file_types=[".pdf"]),
        gr.Textbox(
            label="Ask a question about the document", 
            placeholder="What is this paper about?"
        ),
    ],
    outputs=gr.Textbox(label="Answer"),
    title="QA Bot - Document Question Answering",
    description="Upload a PDF document and ask questions about its content using RAG.",
    examples=[
        ["sample.pdf", "What is this paper about?"],
        ["sample.pdf", "What are the main topics discussed?"],
    ],
)


if __name__ == "__main__":
    # Launch the interface
    interface.launch(share=True)
