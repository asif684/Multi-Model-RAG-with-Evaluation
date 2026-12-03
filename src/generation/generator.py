"""
Answer Generation Module
========================

This module handles answer generation using Groq's LLM API with citation support.
It takes retrieved context documents and generates grounded answers with
inline citations referencing source modalities and page numbers.

Key Features:
- Groq LLM integration (Llama 3.1 70B, Llama 3.2 Vision)
- Automatic citation generation [modality:page]
- Streaming and non-streaming modes
- Configurable system prompts
- Citation tracking and metadata
- Graceful handling of missing context

Architecture:
1. Build context from retrieved chunks with citation markers
2. Construct prompt with system instructions + context + question
3. Call Groq API (streaming or non-streaming)
4. Return answer with citation metadata

Models Supported:
- llama-3.1-70b-versatile (text generation)
- llama-3.2-90b-vision-preview (image description)

Dependencies:
- groq: Groq Python SDK
- config: Configuration management

Usage:
    from generation import create_generator

    generator = create_generator()
    result = generator.generate(query, context_results)

    # Streaming
    for chunk in generator.generate_stream(query, context_results):
        print(chunk, end="", flush=True)
"""

import os
from typing import List, Dict, Any, Optional, Generator
from dataclasses import dataclass
from groq import Groq

from retrieval.retriever import RetrievalResult
from config import config


@dataclass
class GenerationResult:
    """
    Result of answer generation.

    Attributes:
        answer: Generated answer text with inline citations
        citations: List of citation metadata for verification
        metadata: Generation metadata (model, context count, etc.)
    """
    answer: str
    citations: List[Dict[str, Any]]
    metadata: Dict[str, Any]


class GroqGenerator:
    """
    Generates answers using Groq LLM with citation support.

    This class wraps the Groq API to generate answers grounded in
    retrieved context. It automatically inserts citation markers
    [modality:page] into the context and instructs the LLM to
    include them in the answer.

    Citation Format:
        [text:1]     - Text chunk from page 1
        [table:2]    - Table from page 2
        [image:3]    - Image description from page 3

    Configuration (from config.yaml):
    - model: llama-3.1-70b-versatile
    - temperature: 0.1 (focused, deterministic)
    - max_tokens: 2048
    - top_p: 0.9

    Example:
        generator = GroqGenerator()
        result = generator.generate(query, context_results)
        print(result.answer)
        # "Attention computes query-key dot products [text:1].
        #  Multi-head attention captures different relationships [text:2]."
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
    ):
        """
        Initialize Groq generator.

        Args:
            api_key: Groq API key (from config if not provided)
            model: Model name (from config if not provided)
            temperature: Generation temperature (0.0-1.0)
            max_tokens: Maximum tokens in response
            top_p: Top-p sampling parameter
        """
        self.api_key = api_key or config.groq_api_key
        self.model = model or config.llm_model
        self.temperature = temperature or config.get("llm", "temperature", 0.1)
        self.max_tokens = max_tokens or config.get("llm", "max_tokens", 2048)
        self.top_p = top_p or config.get("llm", "top_p", 0.9)

        if not self.api_key:
            raise ValueError("Groq API key required. Set GROQ_API_KEY environment variable.")

        self.client = Groq(api_key=self.api_key)

    def generate(
        self,
        query: str,
        context_results: List[RetrievalResult],
        system_prompt: Optional[str] = None,
        citation_format: str = "[{modality}:{page}]",
        stream: bool = False,
    ) -> GenerationResult:
        """
        Generate answer with citations from retrieved context.

        This is the main generation method. It:
        1. Builds context from retrieved chunks with citation markers
        2. Constructs prompt with system instructions + context + question
        3. Calls Groq API
        4. Returns structured result with answer and citations

        Args:
            query: User's question
            context_results: List of RetrievalResult from retriever
            system_prompt: Optional custom system prompt
            citation_format: Citation marker format string
            stream: Whether to stream response

        Returns:
            GenerationResult with answer, citations, and metadata
        """
        # Build context blocks with citation markers
        context_blocks = []
        citations = []

        for i, result in enumerate(context_results):
            citation_id = i + 1
            modality = result.modality
            page = result.metadata.get("page", "?")

            # Format citation marker
            cite_str = citation_format.format(
                modality=modality,
                page=page,
                id=citation_id,
            )

            # Build context block: [citation] content
            context_block = f"{cite_str} {result.content}"
            context_blocks.append(context_block)

            # Track citation metadata for verification
            citations.append({
                "id": citation_id,
                "modality": modality,
                "page": page,
                "score": result.score,
                "content_preview": result.content[:200],
                "metadata": result.metadata,
            })

        context = "\n\n".join(context_blocks)

        # Default system prompt with citation instructions
        if system_prompt is None:
            system_prompt = """You are a helpful AI assistant that answers questions based on the provided context.
Always cite your sources using the citation markers provided in the context (e.g., [text:1], [table:2]).
If the context doesn't contain enough information to answer the question, say so honestly.
Be concise but comprehensive."""

        # Build user prompt with context and question
        user_prompt = f"""Context:
{context}

Question: {query}

Answer the question based on the context above. Include citations in your answer using the format [modality:page]."""

        # Call Groq API
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            stream=stream,
        )

        if stream:
            # Collect streaming chunks
            answer = ""
            for chunk in response:
                if chunk.choices[0].delta.content:
                    answer += chunk.choices[0].delta.content
        else:
            answer = response.choices[0].message.content

        return GenerationResult(
            answer=answer.strip(),
            citations=citations,
            metadata={
                "model": self.model,
                "num_context_docs": len(context_results),
                "temperature": self.temperature,
            }
        )

    def generate_stream(
        self,
        query: str,
        context_results: List[RetrievalResult],
        system_prompt: Optional[str] = None,
        citation_format: str = "[{modality}:{page}]",
    ) -> Generator[str, None, GenerationResult]:
        """
        Generate streaming answer with citations.

        Yields text chunks as they're generated, then returns final result.

        Args:
            query: User's question
            context_results: Retrieved context documents
            system_prompt: Optional custom system prompt
            citation_format: Format for citations

        Yields:
            Text chunks as they're generated

        Returns:
            Final GenerationResult
        """
        # Build context (same as generate method)
        context_blocks = []
        citations = []

        for i, result in enumerate(context_results):
            citation_id = i + 1
            modality = result.modality
            page = result.metadata.get("page", "?")
            cite_str = citation_format.format(modality=modality, page=page, id=citation_id)
            context_blocks.append(f"{cite_str} {result.content}")
            citations.append({
                "id": citation_id,
                "modality": modality,
                "page": page,
                "score": result.score,
                "content_preview": result.content[:200],
                "metadata": result.metadata,
            })

        context = "\n\n".join(context_blocks)

        if system_prompt is None:
            system_prompt = """You are a helpful AI assistant that answers questions based on the provided context.
Always cite your sources using the citation markers provided in the context (e.g., [text:1], [table:2]).
If the context doesn't contain enough information to answer the question, say so honestly.
Be concise but comprehensive."""

        user_prompt = f"""Context:
{context}

Question: {query}

Answer the question based on the context above. Include citations in your answer using the format [modality:page]."""

        # Stream response from Groq
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            stream=True,
        )

        answer = ""
        for chunk in stream:
            if chunk.choices[0].delta.content:
                text = chunk.choices[0].delta.content
                answer += text
                yield text

        # Return final result
        return GenerationResult(
            answer=answer.strip(),
            citations=citations,
            metadata={
                "model": self.model,
                "num_context_docs": len(context_results),
                "temperature": self.temperature,
            }
        )


def create_generator(**kwargs) -> GroqGenerator:
    """
    Factory function to create GroqGenerator instance.

    Allows dependency injection and easier testing.

    Args:
        **kwargs: Arguments passed to GroqGenerator constructor

    Returns:
        GroqGenerator instance
    """
    return GroqGenerator(**kwargs)