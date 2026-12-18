import httpx
import math
from app.config import Config

def get_embedding(text: str) -> list[float]:
    """
    Generates a numerical embedding vector for the provided text using an 
    OpenAI-compatible embeddings endpoint.

    Embeddings are numerical representations of text that capture semantic meaning,
    allowing us to perform similarity searches in RAG applications.

    Args:
        text: The string content to be converted into a vector.

    Returns:
        A list of floats representing the embedding vector.

    Raises:
        ValueError: If the input text is empty or the generated vector is invalid.
        RuntimeError: If the API call fails, times out, or returns an error.
    """

    # 1. Validation: Ensure the input text is not empty or just whitespace.
    if not text or not text.strip():
        raise ValueError("Input text for embedding cannot be empty.")

    # 2. Setup: Construct the URL and headers.
    # We append /embeddings to the base URL defined in our config.
    url = f"{Config.FREELLMAPI_BASE_URL}/embeddings"
    
    headers = {
        "Authorization": f"Bearer {Config.FREELLMAPI_KEY}",
        "Content-Type": "application/json"
    }

    # 3. Payload: Define the request body using the configured embedding model.
    payload = {
        "model": Config.EMBED_MODEL,
        "input": text
    }

    try:
        # 4. Request: Call the API using httpx.
        # We use a 30-second timeout which is usually sufficient for embeddings.
        with httpx.Client(timeout=30.0) as client:
            response = client.post(url, headers=headers, json=payload)
            
            # Check for HTTP errors (like 401 Unauthorized or 500 Server Error).
            response.raise_for_status()
            
            # Parse the response JSON.
            data = response.json()

            # 5. Extraction: Get the vector from the OpenAI-style response format.
            # Expected structure: data['data'][0]['embedding']
            embedding = data["data"][0]["embedding"]

            # 6. Validation: Ensure the vector is useful.
            if not embedding:
                raise ValueError("API returned an empty embedding vector.")

            # Check that all values are finite numbers (no NaN or Infinity)
            # and that the vector is not just a list of zeros.
            is_zero_vector = True
            for val in embedding:
                if not isinstance(val, (int, float)) or not math.isfinite(val):
                    raise ValueError("Embedding vector contains non-finite or invalid numerical values.")
                if val != 0:
                    is_zero_vector = False

            if is_zero_vector:
                raise ValueError("API returned a zero vector, which is invalid for similarity search.")

            return embedding

    except httpx.TimeoutException:
        raise RuntimeError("The request to the Embedding API timed out.")
    except httpx.HTTPStatusError as e:
        # We report the status code but keep the error message clean of sensitive headers or keys.
        raise RuntimeError(f"Embedding API returned an error status: {e.response.status_code}")
    except httpx.RequestError as e:
        # This catches connection issues, DNS failures, etc.
        raise RuntimeError(f"Failed to connect to the Embedding API: Connection error.")
    except (KeyError, IndexError, TypeError):
        # This handles cases where the JSON structure doesn't match our expectations.
        raise RuntimeError("Embedding API returned an unexpected response format.")
    except ValueError as ve:
        # Re-raise validation errors (like empty input or zero vector)
        raise ve
    except Exception:
        # Catch-all for any other unexpected internal issues.
        raise RuntimeError("An unexpected error occurred while generating the embedding.")

# This block allows you to run this script directly to test it if you have valid credentials.
if __name__ == "__main__":
    try:
        sample_text = "This is a test sentence for embeddings."
        vector = get_embedding(sample_text)
        print(f"Successfully generated embedding!")
        print(f"Vector length: {len(vector)}")
        print(f"First 5 values: {vector[:5]}")
    except Exception as e:
        print(f"Test failed: {e}")
