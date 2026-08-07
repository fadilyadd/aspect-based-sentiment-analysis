"""
Step 3: Embeddings
Using WatsonxEmbeddings from langchain_ibm library
"""

import os
from langchain_ibm import WatsonxEmbeddings

def watsonx_embedding():
    """
    Generate text embeddings using WatsonxEmbeddings from langchain_ibm.
    
    Returns:
        WatsonxEmbeddings instance configured for IBM Watsonx.ai
    """
    # Watsonx.ai credentials - set these environment variables
    watsonx_api_key = os.getenv("WATSONX_API_KEY", "your-api-key")
    watsonx_url = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
    project_id = os.getenv("WATSONX_PROJECT_ID", "your-project-id")
    
    # Initialize Watsonx Embeddings
    embeddings = WatsonxEmbeddings(
        model_id="ibm/slate-125m-english-rtrvr",  # Embedding model
        url=watsonx_url,
        apikey=watsonx_api_key,
        project_id=project_id,
    )
    
    return embeddings
