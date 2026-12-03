"""
Generation module for answer generation with Groq LLM.

Provides answer generation with citation support using Groq's LLM API.

Components:
- GroqGenerator: Main generation class
- GenerationResult: Result container with answer and citations

Usage:
    from generation import create_generator

    generator = create_generator()
    result = generator.generate(query, context_results)
"""

from .generator import GroqGenerator, GenerationResult, create_generator

__all__ = [
    "GroqGenerator",
    "GenerationResult",
    "create_generator",
]