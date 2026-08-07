"""
Step 1: Document Loader
Using PyPDFLoader from langchain_community library
"""

from langchain_community.document_loaders import PyPDFLoader

def document_loader(file_path):
    """
    Load a PDF document using PyPDFLoader from langchain_community.
    
    Args:
        file_path: Path to the PDF file
    
    Returns:
        PyPDFLoader loaded document
    """
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    return documents
