import argparse
import sys
from app.embedding_client import get_embedding
from app.vector_store import get_client, get_collection

def retrieve(question: str, top_k: int = 3):
    """
    Finds the most relevant document chunks for a given question using 
    semantic similarity search.

    This is the "Retrieval" part of RAG. It converts the user's question 
    into a vector and finds the closest matching vectors in the database.

    Args:
        question (str): The user's query or question.
        top_k (int): The number of top matching chunks to return. Defaults to 3.

    Returns:
        list: A list of dictionaries containing the retrieved results.
    """
    
    # 1. Validation: Ensure the question is not empty and top_k is valid
    if not question or not question.strip():
        raise ValueError("The question cannot be empty.")
    
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    # 2. Connect to the Vector Store
    # We use the same client and collection configuration from vector_store.py
    try:
        client = get_client()
        collection = get_collection(client)
    except Exception as e:
        raise RuntimeError(f"Failed to connect to the vector database: {e}")

    # 3. Handle Empty Collection
    # If the database hasn't been indexed yet, we can't retrieve anything.
    if collection.count() == 0:
        print("Warning: The vector store is empty. Please run indexing first.")
        return []

    # 4. Generate Embedding for the Question
    # We must use the SAME model that was used to index the documents.
    try:
        query_vector = get_embedding(question)
    except Exception as e:
        raise RuntimeError(f"Failed to generate embedding for the question: {e}")

    # 5. Perform Similarity Search
    # collection.query() finds the 'top_k' vectors closest to our query_vector.
    try:
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
    except Exception as e:
        raise RuntimeError(f"An error occurred during search: {e}")

    # 6. Format the Results
    # Chroma returns lists within lists. We flatten them and calculate similarity scores.
    formatted_results = []
    
    # Check if we actually got any results
    if not results['ids'] or not results['ids'][0]:
        return []

    for i in range(len(results['ids'][0])):
        chunk_id = results['ids'][0][i]
        text = results['documents'][0][i]
        metadata = results['metadatas'][0][i]
        source = metadata.get('source', 'unknown')
        
        # Chroma with 'cosine' space returns (1 - cosine_similarity).
        # Distance 0.0 means perfect match (Similarity 1.0).
        distance = results['distances'][0][i]
        similarity = 1.0 - distance

        formatted_results.append({
            "rank": i + 1,
            "id": chunk_id,
            "source": source,
            "text": text,
            "cosine_distance": round(float(distance), 4),
            "cosine_similarity": round(float(similarity), 4)
        })

    return formatted_results

def run_retrieval_cli():
    """
    Provides a command-line interface for the retriever.
    Usage: python -m app.retriever "your question" --top_k 3
    """
    parser = argparse.ArgumentParser(description="Retrieve relevant chunks from the RAG Vector Store.")
    parser.add_argument("question", type=str, help="The question you want to find answers for.")
    parser.add_argument("--top_k", type=int, default=3, help="Number of results to return (default: 3).")

    args = parser.parse_args()

    print(f"\n--- Searching for: '{args.question}' ---")
    
    try:
        matches = retrieve(args.question, args.top_k)
        
        if not matches:
            print("No relevant matches found.")
            return

        print(f"Found {len(matches)} relevant matches:\n")
        
        for match in matches:
            print(f"Rank {match['rank']} | Similarity: {match['cosine_similarity']:.4f} | Distance: {match['cosine_distance']:.4f}")
            print(f"Source: {match['source']} (ID: {match['id']})")
            # Show a snippet of the text
            preview = match['text'][:150].replace('\n', ' ')
            print(f"Content: {preview}...")
            print("-" * 50)
            
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)

if __name__ == "__main__":
    run_retrieval_cli()
