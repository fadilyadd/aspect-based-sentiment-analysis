"""
Step 5: Retriever
Defining retriever function using Chroma similarity search
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ibm import WatsonxEmbeddings
from langchain_community.vectorstores import Chroma

def retriever(file):
    """
    Load, split, embed, and convert documents into a retriever using
    similarity search from Chroma vector store.
    
    Args:
        file: Path to the PDF file
    
    Returns:
        Retriever instance for similarity search
    """
    # Step 1: Load document
    loader = PyPDFLoader(file)
    documents = loader.load()
    
    # Step 2: Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )
    chunks = text_splitter.split_documents(documents)
    
    # Step 3: Generate embeddings
    embeddings = watsonx_embedding()
    
    # Step 4: Create vector database
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    # Step 5: Create and return retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    
    return retriever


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
