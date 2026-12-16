import os

def load_documents(directory=None):
    """
    Locates and reads all text documents (.txt) from a specified directory.
    
    This function is a core part of a RAG (Retrieval-Augmented Generation) application.
    It prepares your raw data by reading text files into a format the application can process.

    Args:
        directory (str, optional): The path to the folder containing your documents. 
                                   If not provided, it looks for 'data/documents' 
                                   in the project folder.

    Returns:
        list: A list of dictionaries. Each dictionary contains:
              - 'source': The filename of the document.
              - 'text': The actual text content found inside the file.
    """
    
    # 1. Locate the documents folder
    # If no directory is provided, we find 'data/documents' relative to this script.
    if directory is None:
        # __file__ is the path to this script (app/document_loader.py)
        # os.path.dirname(__file__) gives us the 'app' folder
        current_script_dir = os.path.dirname(os.path.abspath(__file__))
        # os.path.dirname() again takes us up one level to the project root
        project_root = os.path.dirname(current_script_dir)
        # Now we point to the data/documents folder
        directory = os.path.join(project_root, 'data', 'documents')
    
    # 2. Detect missing directory
    # If the folder doesn't exist at all, we can't load anything.
    if not os.path.exists(directory):
        print(f"Error: The directory '{directory}' was not found.")
        return []
    
    # 3. Get all files and sort them alphabetically
    # Sorting ensures that the documents are always processed in the same order.
    try:
        all_entries = os.listdir(directory)
        # We sort them now so the result is predictable
        all_entries.sort()
    except Exception as e:
        print(f"Error: Could not read the contents of '{directory}': {e}")
        return []

    # Filter to keep only files ending in .txt
    txt_files = [f for f in all_entries if f.endswith('.txt')]
    
    # 4. Detect empty directory
    # If there are no .txt files, we warn the user.
    if not txt_files:
        print(f"Warning: No .txt files found in '{directory}'.")
        return []
    
    documents = []
    
    # 5. Read each document one by one
    for filename in txt_files:
        # Create the full path to the file
        file_path = os.path.join(directory, filename)
        
        try:
            # We use encoding='utf-8' to handle special characters correctly
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read().strip()
                
                # 6. Detect empty documents
                # If a file exists but has no text, we let the developer know.
                if not content:
                    print(f"Warning: The document '{filename}' is empty.")
                
                # Add the data to our list as a dictionary
                documents.append({
                    "source": filename,
                    "text": content
                })
        except Exception as e:
            # If a specific file fails to read, we skip it and show the error
            print(f"Error: Failed to read '{filename}': {e}")
            
    return documents

# This block allows you to run this script directly to test it!
if __name__ == "__main__":
    # Test the loader with default settings
    loaded_docs = load_documents()
    
    print(f"\n--- Loading Summary ---")
    print(f"Total documents found: {len(loaded_docs)}")
    
    for doc in loaded_docs:
        # Show the filename and the first 50 characters of text
        preview = doc['text'][:50].replace('\n', ' ')
        print(f"Source: {doc['source']} | Length: {len(doc['text'])} | Preview: {preview}...")
