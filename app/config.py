import os
from dotenv import load_dotenv

# Load environment variables from a .env file in the project root.
# load_dotenv() searches for a .env file in the current directory or its parents.
# This allows us to separate configuration and secrets from the source code.
load_dotenv()

class Config:
    """
    Configuration class to hold application settings.
    All values are retrieved from environment variables to avoid hardcoding 
    sensitive information or environment-specific settings.
    """

    # FREELLMAPI_BASE_URL: The base URL for the LLM API provider.
    # This points the application to the correct endpoint (e.g., a local proxy or a cloud provider).
    FREELLMAPI_BASE_URL = os.getenv("FREELLMAPI_BASE_URL")

    # FREELLMAPI_KEY: The API key used for authenticating requests to the LLM API.
    # This is a sensitive credential and must be kept secure.
    FREELLMAPI_KEY = os.getenv("FREELLMAPI_KEY")

    # EMBED_MODEL: The name of the model used for generating vector embeddings.
    # E.g., 'bge-m3'. Used for RAG or semantic search tasks.
    EMBED_MODEL = os.getenv("EMBED_MODEL")

    # ANSWER_MODEL: The name of the primary LLM used to generate responses to user queries.
    # E.g., 'gemini-2.5-flash'.
    ANSWER_MODEL = os.getenv("ANSWER_MODEL")

    # JUDGE_MODEL: The name of the model used for evaluation or 'judging' of other model outputs.
    # E.g., '@cf/meta/llama-3.3-70b-instruct-fp8-fast'.
    JUDGE_MODEL = os.getenv("JUDGE_MODEL")

    @classmethod
    def validate(cls):
        """
        Validates that all required configuration variables are present.
        If a variable is missing, it raises a RuntimeError.
        To keep secrets out of logs, it only mentions the name of the missing variable.
        """
        required_vars = [
            "FREELLMAPI_BASE_URL",
            "FREELLMAPI_KEY",
            "EMBED_MODEL",
            "ANSWER_MODEL",
            "JUDGE_MODEL"
        ]
        missing = [v for v in required_vars if not getattr(cls, v)]
        if missing:
            # We explicitly list the missing keys but NOT their values to ensure 
            # no partial or default values are leaked into logs or error messages.
            raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

# Automatically validate configuration on module import to catch errors early.
Config.validate()
