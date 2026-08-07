"""
Step 2: Text Splitter
Using RecursiveCharacterTextSplitter from langchain
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

def text_splitter(documents):
    """
    Split loaded documents into manageable text chunks using 
    RecursiveCharacterTextSplitter.
    
    Args:
        documents: Documents loaded from document_loader
    
    Returns:
        List of text chunks
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len,
    )
    
    chunks = text_splitter.split_documents(documents)
    
    return chunks
