from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(documents, chunk_size=200, chunk_overlap=40):
    """
    Splits a list of documents into smaller, manageable chunks.
    
    This is a critical step in RAG. Large documents are broken down so that 
    the AI can find and process the most relevant snippets quickly.

    Args:
        documents (list): A list of dictionaries from document_loader.py, 
                          each with 'source' and 'text' keys.
        chunk_size (int): The maximum number of characters in each chunk. 
                          Defaults to 200.
        chunk_overlap (int): The number of characters to overlap between 
                             consecutive chunks. This helps maintain context. 
                             Defaults to 40.

    Returns:
        list: A list of dictionaries, where each dictionary contains:
              - 'id': A unique identifier for the chunk.
              - 'source': The original filename the chunk came from.
              - 'text': The text content of the chunk.
    """
    
    # 1. Validation: Ensure chunk_size and chunk_overlap make sense
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
        
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    # 2. Initialize the RecursiveCharacterTextSplitter
    # This splitter is "smart" - it tries to split on paragraphs, then sentences, 
    # then words to keep related text together as much as possible.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )

    all_chunks = []

    # 3. Process each document in the collection
    for doc in documents:
        source_name = doc.get('source', 'unknown')
        text_content = doc.get('text', '')

        # Skip empty documents if any slipped through
        if not text_content:
            continue

        # 4. Split the text into chunks
        # .split_text() returns a simple list of strings
        chunks = text_splitter.split_text(text_content)

        # 5. Create a record for each chunk with a unique ID
        for index, chunk_text in enumerate(chunks):
            # Create a unique ID like "investor_faq.txt_chunk_0"
            chunk_id = f"{source_name}_chunk_{index}"
            
            all_chunks.append({
                "id": chunk_id,
                "source": source_name,
                "text": chunk_text
            })

    return all_chunks

# Example usage for testing when running the file directly
if __name__ == "__main__":
    # Mock data resembling the output of document_loader.py
    sample_docs = [
        {
            "source": "test_doc.txt",
            "text": "This is a long sentence used to test our chunking capability. " * 10
        }
    ]
    
    try:
        # Run the chunker with default settings
        result_chunks = chunk_documents(sample_docs)
        
        print(f"--- Chunking Summary ---")
        print(f"Original documents: {len(sample_docs)}")
        print(f"Total chunks created: {len(result_chunks)}\n")
        
        # Display the first few chunks
        for chunk in result_chunks[:3]:
            print(f"ID: {chunk['id']}")
            print(f"Source: {chunk['source']}")
            print(f"Text Preview: {chunk['text'][:60]}...")
            print("-" * 20)
            
    except Exception as e:
        print(f"Error during chunking: {e}")
