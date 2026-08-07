"""
Step 4: Vector Database
Storing embeddings using Chroma
"""

from langchain_community.vectorstores import Chroma

def vector_database(chunks, embeddings):
    """
    Store embeddings in a Chroma vector database.
    
    Args:
        chunks: Text chunks from text_splitter
        embeddings: Embedding model from watsonx_embedding
    
    Returns:
        Chroma vector store
    """
    # Create Chroma vector store from documents
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    # Persist the database
    vectorstore.persist()
    
    return vectorstore
