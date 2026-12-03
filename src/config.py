"""
Configuration Management Module
================================

This module provides centralized configuration management for the Multi-Model RAG system.
It implements the Singleton pattern to ensure a single configuration instance throughout the application.

Features:
- Loads configuration from YAML file (config.yaml)
- Loads environment variables from .env file
- Environment variables override YAML settings (priority: env > yaml > defaults)
- Type conversion for numeric and boolean values
- Singleton pattern ensures consistent config across the application

Usage:
    from config import config

    # Access config values
    model_name = config.embedding_model
    top_k = config.get("retrieval", "top_k")

    # Or access via properties
    api_key = config.groq_api_key
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from dotenv import load_dotenv


class Config:
    """
    Central configuration manager loading from YAML and environment variables.

    This class implements the Singleton pattern to ensure only one configuration
    instance exists throughout the application lifecycle. Configuration is loaded
    once on first access and cached for subsequent calls.

    Configuration priority (highest to lowest):
    1. Environment variables (highest priority)
    2. YAML configuration file (config.yaml)
    3. Hardcoded defaults (lowest priority)
    """

    _instance: Optional["Config"] = None
    _config: Dict[str, Any] = {}

    def __new__(cls) -> "Config":
        """
        Singleton pattern implementation.

        Ensures only one Config instance is created. On first call, creates
        the instance and loads configuration. Subsequent calls return the
        cached instance.

        Returns:
            Config: The singleton configuration instance
        """
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_config()
        return cls._instance

    def _load_config(self) -> None:
        """
        Load configuration from YAML file and environment variables.

        Loading order:
        1. Load .env file (if exists) - sets environment variables
        2. Load config.yaml - base configuration
        3. Apply environment variable overrides
        """
        # Load .env file if exists - this populates os.environ
        # Path goes up 3 levels: src/config.py -> src/ -> project_root/
        env_path = Path(__file__).parent.parent.parent / ".env"
        if env_path.exists():
            load_dotenv(env_path)

        # Load YAML config file
        # Path: src/config.py -> src/ -> project_root/config.yaml
        config_path = Path(__file__).parent.parent / "config.yaml"
        if config_path.exists():
            with open(config_path, "r") as f:
                self._config = yaml.safe_load(f) or {}
        else:
            self._config = {}

        # Apply environment variable overrides (highest priority)
        self._override_from_env()

    def _override_from_env(self) -> None:
        """
        Override config values from environment variables.

        Environment variables take precedence over YAML config.
        Supports automatic type conversion for:
        - Integers: port, chunk_size, chunk_overlap, top_k, rerank_top_k, max_tokens, batch_size
        - Floats: temperature, score_threshold
        - Booleans: stream, normalize_embeddings, extract_images, extract_tables

        Maps environment variable names to config sections and keys.
        """
        # Mapping: ENV_VAR_NAME -> (config_section, config_key)
        env_mappings = {
            "GROQ_API_KEY": ("llm", "api_key"),
            "HF_TOKEN": ("embedding", "hf_token"),
            "QDRANT_HOST": ("qdrant", "host"),
            "QDRANT_PORT": ("qdrant", "port"),
            "QDRANT_API_KEY": ("qdrant", "api_key"),
            "EMBEDDING_MODEL": ("embedding", "model"),
            "EMBEDDING_DEVICE": ("embedding", "device"),
            "LLM_MODEL": ("llm", "model"),
            "LLM_TEMPERATURE": ("llm", "temperature"),
            "LLM_MAX_TOKENS": ("llm", "max_tokens"),
            "VISION_LLM_MODEL": ("vision_llm", "model"),
            "RERANKER_MODEL": ("reranker", "model"),
            "RETRIEVAL_TOP_K": ("retrieval", "top_k"),
            "RERANK_TOP_K": ("retrieval", "rerank_top_k"),
            "CHUNK_SIZE": ("chunking", "chunk_size"),
            "CHUNK_OVERLAP": ("chunking", "chunk_overlap"),
        }

        for env_var, (section, key) in env_mappings.items():
            value = os.getenv(env_var)
            if value is not None:
                # Ensure section exists in config
                if section not in self._config:
                    self._config[section] = {}

                # Type conversion based on key name patterns
                if key in ["port", "chunk_size", "chunk_overlap", "top_k", "rerank_top_k", "max_tokens", "batch_size"]:
                    # Integer conversion
                    try:
                        value = int(value)
                    except ValueError:
                        pass  # Keep as string if conversion fails
                elif key in ["temperature", "score_threshold"]:
                    # Float conversion
                    try:
                        value = float(value)
                    except ValueError:
                        pass
                elif key in ["stream", "normalize_embeddings", "extract_images", "extract_tables"]:
                    # Boolean conversion
                    value = value.lower() in ("true", "1", "yes")

                # Set the converted value
                self._config[section][key] = value

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """
        Get a configuration value.

        Args:
            section: Configuration section name (e.g., "retrieval", "llm")
            key: Key within the section (e.g., "top_k", "model")
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        return self._config.get(section, {}).get(key, default)

    def get_section(self, section: str) -> Dict[str, Any]:
        """
        Get an entire configuration section.

        Args:
            section: Section name to retrieve

        Returns:
            Dictionary of all key-value pairs in the section, empty dict if not found
        """
        return self._config.get(section, {})

    @property
    def groq_api_key(self) -> Optional[str]:
        """Get Groq API key from environment variable."""
        return os.getenv("GROQ_API_KEY")

    @property
    def hf_token(self) -> Optional[str]:
        """Get Hugging Face token from environment variable."""
        return os.getenv("HF_TOKEN")

    @property
    def qdrant_host(self) -> str:
        """Get Qdrant host, defaulting to localhost."""
        return self.get("qdrant", "host", "localhost")

    @property
    def qdrant_port(self) -> int:
        """Get Qdrant port, defaulting to 6333."""
        return self.get("qdrant", "port", 6333)

    @property
    def embedding_model(self) -> str:
        """Get embedding model name, defaulting to BGE-small."""
        return self.get("embedding", "model", "BAAI/bge-small-en-v1.5")

    @property
    def embedding_device(self) -> str:
        """Get embedding device (cpu/cuda/mps), defaulting to cpu."""
        return self.get("embedding", "device", "cpu")

    @property
    def llm_model(self) -> str:
        """Get LLM model name, defaulting to Llama 3.1 70B on Groq."""
        return self.get("llm", "model", "llama-3.1-70b-versatile")

    @property
    def vision_llm_model(self) -> str:
        """Get Vision LLM model for image description."""
        return self.get("vision_llm", "model", "llama-3.2-90b-vision-preview")

    @property
    def reranker_model(self) -> str:
        """Get cross-encoder reranker model name."""
        return self.get("reranker", "model", "cross-encoder/ms-marco-MiniLM-L-6-v2")


# Global singleton instance - import this from other modules
# Usage: from config import config
config = Config()