import os
import chromadb
from chromadb.config import Settings
from app.config import Config
from app.embedding_client import get_embedding
from app.document_loader import load_documents
from app.chunker import chunk_documents

def get_client():
    """
    Creates and returns a persistent ChromaDB client.
    The data is stored locally in the 'chroma_db' directory.
    """
    # Define the path for the database relative to the project root
    db_path = os.path.join(os.getcwd(), "chroma_db")
    
    # Initialize the client with persistence enabled
    return chromadb.PersistentClient(path=db_path)

def get_collection_name():
    """
    Generates a collection name based on the configured embedding model.
    This ensures that vectors from different models are stored separately.
    """
    # Sanitize the model name for use as a collection name (alphanumeric, underscores, hyphens)
    safe_name = Config.EMBED_MODEL.replace("/", "_").replace("-", "_").replace(".", "_")
    return f"rag_collection_{safe_name}"

def get_collection(client):
    """
    Returns the ChromaDB collection for the current model.
    Configures the distance metric to 'cosine'.
    """
    collection_name = get_collection_name()
    
    # We use 'cosine' distance as requested. 
    # 'embedding_function=None' ensures Chroma doesn't try to generate its own embeddings.
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None
    )

def index_chunks(chunks):
    """
    Processes chunks by generating embeddings and storing them in ChromaDB.
    Validates dimensions, uses upsert for idempotency, and removes stale records.
    """
    if not chunks:
        print("No chunks provided for indexing.")
        return

    client = get_client()
    collection = get_collection(client)
    
    print(f"Connecting to collection: '{get_collection_name()}'")
    
    # 1. Fetch all existing IDs to identify stale records later
    existing_ids = set(collection.get()["ids"])
    new_ids = []
    texts = []
    embeddings = []
    metadatas = []
    
    expected_dim = None
    
    print(f"Generating embeddings for {len(chunks)} chunks...")
    
    for i, chunk in enumerate(chunks):
        chunk_id = chunk['id']
        text = chunk['text']
        source = chunk['source']
        
        # Call our embedding client
        vector = get_embedding(text)
        
        # 2. Dimension Validation
        current_dim = len(vector)
        if expected_dim is None:
            expected_dim = current_dim
        elif current_dim != expected_dim:
            raise ValueError(f"Dimension mismatch! Expected {expected_dim}, got {current_dim} at chunk {chunk_id}")
            
        new_ids.append(chunk_id)
        texts.append(text)
        embeddings.append(vector)
        metadatas.append({"source": source})
        
        if (i + 1) % 5 == 0 or (i + 1) == len(chunks):
            print(f"  Processed {i + 1}/{len(chunks)} chunks...")

    # 3. Upsert into ChromaDB
    # Upsert updates existing records with the same ID or adds new ones.
    print("Upserting records into ChromaDB...")
    collection.upsert(
        ids=new_ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )
    
    # 4. Remove Stale Records
    # Stale records are IDs that were in the database but are NOT in the current batch.
    stale_ids = list(existing_ids - set(new_ids))
    if stale_ids:
        print(f"Removing {len(stale_ids)} stale chunk IDs from the database...")
        collection.delete(ids=stale_ids)
    
    print("Indexing complete!")
    print(f"Final collection size: {collection.count()} chunks.")

def run_indexing_pipeline():
    """
    Orchestrates the full pipeline: Load -> Chunk -> Index.
    """
    print("\n=== Starting RAG Indexing Pipeline ===")
    
    # Step 1: Load documents
    print("\n1. Loading documents from data/documents...")
    docs = load_documents()
    if not docs:
        print("No documents found. Pipeline stopped.")
        return

    # Step 2: Chunk documents
    print(f"\n2. Chunking {len(docs)} documents...")
    chunks = chunk_documents(docs)
    print(f"Created {len(chunks)} total chunks.")

    # Step 3: Generate embeddings and index
    print("\n3. Generating embeddings and updating Vector Store...")
    try:
        index_chunks(chunks)
    except Exception as e:
        print(f"\nERROR during indexing: {e}")
        return

    print("\n=== Pipeline Execution Finished Successfully ===\n")

if __name__ == "__main__":
    # This allows running the script via 'python -m app.vector_store'
    run_indexing_pipeline()
