import httpx
from app.config import Config

def chat(question: str, system_instruction: str = "You are a helpful assistant.") -> str:
    """
    Sends a question to the LLM via an OpenAI-compatible chat completions endpoint.
    
    Args:
        question: The user's query.
        system_instruction: Optional instructions to set the behavior of the assistant.
        
    Returns:
        The generated text response from the model.
        
    Raises:
        RuntimeError: If the API call fails, times out, or returns an unexpected format.
    """
    
    # Construct the full endpoint URL. 
    # Config.FREELLMAPI_BASE_URL is expected to be the base (e.g., http://.../v1)
    url = f"{Config.FREELLMAPI_BASE_URL}/chat/completions"
    
    # Prepare the headers. We use the API key for Bearer authentication.
    # We never log this key to ensure security.
    headers = {
        "Authorization": f"Bearer {Config.FREELLMAPI_KEY}",
        "Content-Type": "application/json"
    }
    
    # Prepare the payload following the OpenAI chat completions format.
    payload = {
        "model": Config.ANSWER_MODEL,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": question}
        ],
        "temperature": 0.7
    }

    try:
        # Use httpx to perform a synchronous POST request.
        # We set a reasonable timeout (e.g., 60 seconds) to avoid hanging indefinitely.
        with httpx.Client(timeout=60.0) as client:
            response = client.post(url, headers=headers, json=payload)
            
            # Check for HTTP errors (4xx or 5xx).
            # This raises an httpx.HTTPStatusError if the response was unsuccessful.
            response.raise_for_status()
            
            # Parse the JSON response.
            data = response.json()
            
            # Extract the content from the expected OpenAI-style response structure:
            # data['choices'][0]['message']['content']
            return data["choices"][0]["message"]["content"]

    except httpx.TimeoutException:
        raise RuntimeError("The request to the LLM API timed out.")
    except httpx.HTTPStatusError as e:
        # We log the status code but avoid logging the full request/headers to protect the API key.
        raise RuntimeError(f"LLM API returned an error status: {e.response.status_code}")
    except (KeyError, IndexError, ValueError):
        # This handles cases where the JSON is valid but the structure isn't what we expected.
        raise RuntimeError("LLM API returned an unexpected response format.")
    except Exception as e:
        # Catch-all for any other unexpected issues (e.g., network connectivity).
        raise RuntimeError(f"An unexpected error occurred while calling the LLM API: {str(e)}")
