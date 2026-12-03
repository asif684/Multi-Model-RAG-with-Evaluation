"""
Langfuse Observability Client
==============================

Provides Langfuse integration for LLM observability including:
- Trace management for RAG queries
- Generation logging (LLM calls)
- Retrieval and reranking spans
- User feedback collection
- Evaluation score logging
- Prompt management
"""

import os
import uuid
import time
import json
import logging
from typing import Optional, Dict, Any, List, Callable, Any
from functools import wraps
from dataclasses import dataclass, field
from datetime import datetime
from contextlib import contextmanager

from langfuse import Langfuse
from langfuse.model import CreateTrace, CreateObservation, CreateScore

from config import config


logger = logging.getLogger(__name__)


@dataclass
class TraceConfig:
    """Configuration for a trace."""
    name: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)


class LangfuseClient:
    """
    Langfuse client for LLM observability.

    Provides high-level interface for tracing LLM operations,
    tracking costs, latencies, and collecting feedback.
    """

    def __init__(
        self,
        public_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        host: Optional[str] = None,
        enabled: bool = True,
    ):
        """
        Initialize Langfuse client.

        Args:
            public_key: Langfuse public key (from config if not provided)
            secret_key: Langfuse secret key (from config if not provided)
            host: Langfuse host URL (from config if not provided)
            enabled: Whether tracing is enabled
        """
        self.enabled = enabled and config.get("langfuse", "enabled", True)

        if not self.enabled:
            self.client = None
            logger.info("Langfuse tracing disabled")
            return

        self.public_key = public_key or config.get("langfuse", "public_key") or os.getenv("LANGFUSE_PUBLIC_KEY")
        self.secret_key = secret_key or config.get("langfuse", "secret_key") or os.getenv("LANGFUSE_SECRET_KEY")
        self.host = host or config.get("langfuse", "host") or os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

        if not self.public_key or not self.secret_key:
            logger.warning("Langfuse keys not configured. Tracing disabled.")
            self.enabled = False
            self.client = None
            return

        try:
            self.client = Langfuse(
                public_key=self.public_key,
                secret_key=self.secret_key,
                host=self.host,
            )
            logger.info(f"Langfuse client initialized: {self.host}")
        except Exception as e:
            logger.error(f"Failed to initialize Langfuse client: {e}")
            self.enabled = False
            self.client = None

    def is_enabled(self) -> bool:
        """Check if Langfuse is enabled and configured."""
        return self.enabled and self.client is not None

    # ==================== Tracing ====================

    def create_trace(
        self,
        name: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        input_data: Optional[Dict[str, Any]] = None,
        output_data: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
    ) -> Optional[str]:
        """
        Create a new trace.

        Args:
            name: Trace name (e.g., "rag_query", "document_ingestion")
            user_id: Optional user identifier
            session_id: Optional session identifier
            input_data: Input data for the trace
            output_data: Output data from the trace
            metadata: Additional metadata
            tags: List of tags for filtering

        Returns:
            Trace ID if successful, None if disabled
        """
        if not self.is_enabled():
            return None

        try:
            trace = self.client.trace(
                name=name,
                user_id=user_id,
                session_id=session_id,
                input=input_data,
                output=output_data,
                metadata=metadata or {},
                tags=tags or [],
            )
            return trace.id
        except Exception as e:
            logger.error(f"Failed to create trace: {e}")
            return None

    @contextmanager
    def trace(
        self,
        name: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        input_data: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
    ):
        """
        Context manager for tracing a block of code.

        Usage:
            with langfuse.trace("rag_query") as trace_id:
                result = rag.query(query)
                langfuse.update_trace(trace_id, output=result)
        """
        trace_id = None
        start_time = time.time()

        if self.is_enabled():
            try:
                trace = self.client.trace(
                    name=name,
                    user_id=user_id,
                    session_id=session_id,
                    input=input_data,
                    metadata=metadata or {},
                    tags=tags or [],
                )
                trace_id = trace.id
            except Exception as e:
                logger.error(f"Failed to start trace: {e}")

        try:
            yield trace_id
        finally:
            if trace_id and self.is_enabled():
                try:
                    self.client.flush()
                except Exception as e:
                    logger.error(f"Failed to flush trace: {e}")

    def update_trace(
        self,
        trace_id: str,
        output: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """Update an existing trace with output data."""
        if not self.is_enabled() or not trace_id:
            return

        try:
            self.client.trace(
                id=trace_id,
                output=output,
                metadata=metadata,
            )
        except Exception as e:
            logger.error(f"Failed to update trace: {e}")

    # ==================== Observations (Spans) ====================

    def create_observation(
        self,
        trace_id: str,
        name: str,
        observation_type: str = "span",  # "span", "generation", "retrieval"
        input_data: Optional[Dict[str, Any]] = None,
        output_data: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        level: str = "DEFAULT",
        status_message: Optional[str] = None,
    ) -> Optional[str]:
        """
        Create an observation (span) within a trace.

        Args:
            trace_id: Parent trace ID
            name: Observation name (e.g., "retrieval", "reranking", "generation")
            observation_type: Type - "span", "generation", "retrieval"
            input_data: Input data
            output_data: Output data
            metadata: Additional metadata
            start_time: Start timestamp
            end_time: End timestamp
            level: Log level
            status_message: Status message

        Returns:
            Observation ID
        """
        if not self.is_enabled() or not trace_id:
            return None

        try:
            observation = self.client.observation(
                trace_id=trace_id,
                name=name,
                type=observation_type,
                input=input_data,
                output=output_data,
                metadata=metadata or {},
                start_time=start_time or datetime.now(),
                end_time=end_time,
                level=level,
                status_message=status_message,
            )
            return observation.id
        except Exception as e:
            logger.error(f"Failed to create observation: {e}")
            return None

    @contextmanager
    def observe(
        self,
        trace_id: str,
        name: str,
        observation_type: str = "span",
        input_data: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """Context manager for creating an observation span."""
        obs_id = None
        start_time = datetime.now()

        if self.is_enabled() and trace_id:
            try:
                obs = self.client.observation(
                    trace_id=trace_id,
                    name=name,
                    type=observation_type,
                    input=input_data,
                    metadata=metadata or {},
                    start_time=start_time,
                )
                observation_id = obs.id
            except Exception as e:
                logger.error(f"Failed to start observation: {e}")
                observation_id = None
        else:
            observation_id = None

        try:
            yield observation_id
        finally:
            if observation_id and self.is_enabled():
                try:
                    self.client.observation(
                        id=observation_id,
                        end_time=datetime.now(),
                    )
                except Exception as e:
                    logger.error(f"Failed to end observation: {e}")

    # ==================== Generations (LLM Calls) ====================

    def log_generation(
        self,
        trace_id: str,
        name: str,
        model: str,
        prompt: str,
        completion: str,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
        cost: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> Optional[str]:
        """
        Log an LLM generation call.

        Args:
            trace_id: Parent trace ID
            name: Generation name (e.g., "answer_generation")
            model: Model name (e.g., "llama-3.1-70b-versatile")
            prompt: Input prompt
            completion: Model completion
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            total_tokens: Total tokens
            cost: Estimated cost in USD
            metadata: Additional metadata
            start_time: Start timestamp
            end_time: End timestamp

        Returns:
            Generation ID
        """
        if not self.is_enabled() or not trace_id:
            return None

        try:
            generation = self.client.generation(
                trace_id=trace_id,
                name=name,
                model=model,
                prompt=prompt,
                completion=completion,
                usage={
                    "input": input_tokens,
                    "output": output_tokens,
                    "total": total_tokens,
                } if any([input_tokens, output_tokens, total_tokens]) else None,
                cost=cost,
                metadata=metadata or {},
                start_time=start_time,
                end_time=end_time,
            )
            return generation.id
        except Exception as e:
            logger.error(f"Failed to log generation: {e}")
            return None

    @contextmanager
    def generation(
        self,
        trace_id: str,
        name: str,
        model: str,
        prompt: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """Context manager for tracking an LLM generation."""
        start_time = datetime.now()
        completion = None

        try:
            yield lambda completion_text: setattr(self, '_completion', completion_text)
        finally:
            end_time = datetime.now()
            if hasattr(self, '_completion'):
                completion = self._completion
                self.log_generation(
                    trace_id=trace_id,
                    name=name,
                    model=model,
                    prompt=prompt,
                    completion=completion,
                    start_time=start_time,
                    end_time=end_time,
                )

    # ==================== Scoring / Feedback ====================

    def score(
        self,
        trace_id: str,
        name: str,
        value: float,
        comment: Optional[str] = None,
        data_type: str = "NUMERIC",
    ) -> Optional[str]:
        """
        Add a score/feedback to a trace.

        Args:
            trace_id: Trace ID
            name: Score name (e.g., "helpfulness", "accuracy", "user_feedback")
            value: Score value (0-1 for numeric)
            comment: Optional comment
            data_type: "NUMERIC" or "CATEGORICAL"

        Returns:
            Score ID
        """
        if not self.is_enabled() or not trace_id:
            return None

        try:
            score = self.client.score(
                trace_id=trace_id,
                name=name,
                value=value,
                comment=comment,
                data_type=data_type,
            )
            return score.id
        except Exception as e:
            logger.error(f"Failed to create score: {e}")
            return None

    def user_feedback(
        self,
        trace_id: str,
        value: float,
        comment: Optional[str] = None,
    ) -> Optional[str]:
        """Record user feedback (thumbs up/down)."""
        return self.score(
            trace_id=trace_id,
            name="user_feedback",
            value=value,
            comment=comment,
            data_type="NUMERIC",
        )

    # ==================== Prompt Management ====================

    def get_prompt(self, name: str, version: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Get a prompt by name and optional version."""
        if not self.is_enabled():
            return None

        try:
            return self.client.get_prompt(name=name, version=version)
        except Exception as e:
            logger.error(f"Failed to get prompt: {e}")
            return None

    def create_prompt(
        self,
        name: str,
        prompt: str,
        labels: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Create or update a prompt."""
        if not self.is_enabled():
            return None

        try:
            prompt_obj = self.client.create_prompt(
                name=name,
                prompt=prompt,
                labels=labels or [],
            )
            return prompt_obj.id
        except Exception as e:
            logger.error(f"Failed to create prompt: {e}")
            return None

    # ==================== Flush ====================

    def flush(self):
        """Flush all pending data to Langfuse."""
        if self.is_enabled():
            try:
                self.client.flush()
            except Exception as e:
                logger.error(f"Failed to flush: {e}")

    def shutdown(self):
        """Gracefully shutdown the client."""
        if self.is_enabled():
            try:
                self.client.shutdown()
            except Exception as e:
                logger.error(f"Failed to shutdown: {e}")


# ==================== Decorators ====================

def trace_llm_call(
    name: str,
    model: Optional[str] = None,
    trace_input: bool = True,
    trace_output: bool = True,
):
    """
    Decorator to automatically trace an LLM call function.

    Usage:
        @trace_llm_call("answer_generation", model="llama-3.1-70b")
        def generate_answer(query, context):
            return llm.generate(query, context)
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            langfuse = get_langfuse_client()

            if not langfuse.is_enabled():
                return func(*args, **kwargs)

            # Create trace
            trace_id = langfuse.create_trace(
                name=func.__name__,
                metadata={"function": func.__name__},
                tags=["llm_call"],
            )

            start_time = datetime.now()

            try:
                # Execute function
                result = func(*args, **kwargs)

                # Log generation if it's an LLM call
                if langfuse.is_enabled():
                    langfuse.log_generation(
                        trace_id=trace_id,
                        name=func.__name__,
                        model=kwargs.get("model", "unknown"),
                        prompt=str(args[0]) if args else str(kwargs),
                        completion=str(result),
                        start_time=start_time,
                        end_time=datetime.now(),
                    )

                return result
            except Exception as e:
                logger.error(f"Function {func.__name__} failed: {e}")
                if trace_id and langfuse.is_enabled():
                    langfuse.client.trace(id=trace_id, output={"error": str(e)})
                raise
            finally:
                if langfuse.is_enabled():
                    langfuse.flush()

            return result

        return wrapper


def trace_retrieval(name: str = "retrieval"):
    """Decorator to trace retrieval operations."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            langfuse = get_langfuse_client()

            if not langfuse.is_enabled():
                return func(*args, **kwargs)

            trace_id = langfuse.create_trace(
                name=f"retrieval_{name}",
                tags=["retrieval"],
            )

            start_time = datetime.now()
            observation_id = None

            if langfuse.is_enabled() and trace_id:
                obs_id = langfuse.create_observation(
                    trace_id=trace_id,
                    name=f"retrieval_{name}",
                    observation_type="retrieval",
                    start_time=datetime.now(),
                )
                observation_id = obs_id

            try:
                result = func(*args, **kwargs)

                if langfuse.is_enabled() and trace_id:
                    langfuse.client.observation(
                        id=observation_id,
                        end_time=datetime.now(),
                        output={"num_results": len(result) if isinstance(result, list) else 1},
                    )

                return result
            except Exception as e:
                if langfuse.is_enabled() and trace_id:
                    langfuse.client.observation(
                        id=observation_id,
                        end_time=datetime.now(),
                        status_message=str(e),
                        level="ERROR",
                    )
                raise
            finally:
                if langfuse.is_enabled():
                    langfuse.flush()

        return wrapper


def trace_reranking(name: str = "reranking"):
    """Decorator to trace cross-encoder reranking."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            langfuse = get_langfuse_client()

            if not langfuse.is_enabled():
                return func(*args, **kwargs)

            trace_id = langfuse.create_trace(
                name=f"reranking_{name}",
                tags=["reranking"],
            )

            start_time = datetime.now()
            observation_id = None

            if langfuse.is_enabled() and trace_id:
                obs_id = langfuse.create_observation(
                    trace_id=trace_id,
                    name=f"reranking_{name}",
                    observation_type="span",
                    start_time=datetime.now(),
                )
                observation_id = obs_id

            try:
                result = func(*args, **kwargs)

                if langfuse.is_enabled() and trace_id:
                    langfuse.client.observation(
                        id=observation_id,
                        end_time=datetime.now(),
                        output={"reranked_count": len(result) if isinstance(result, list) else 1},
                    )

                return result
            except Exception as e:
                if langfuse.is_enabled() and trace_id:
                    langfuse.client.observation(
                        id=observation_id,
                        end_time=datetime.now(),
                        status_message=str(e),
                        level="ERROR",
                    )
                raise
            finally:
                if langfuse.is_enabled():
                    langfuse.flush()

            return result

        return wrapper


# ==================== Global Client ====================

_langfuse_client: Optional[LangfuseClient] = None


def get_langfuse_client() -> LangfuseClient:
    """Get or create the global Langfuse client."""
    global _langfuse_client

    if _langfuse_client is None:
        _langfuse_client = LangfuseClient()

    return _langfuse_client


def init_langfuse(
    public_key: Optional[str] = None,
    secret_key: Optional[str] = None,
    host: Optional[str] = None,
    enabled: bool = True,
) -> LangfuseClient:
    """Initialize the global Langfuse client."""
    global _langfuse_client
    _langfuse_client = LangfuseClient(
        public_key=public_key,
        secret_key=secret_key,
        host=host,
        enabled=enabled,
    )
    return _langfuse_client


def shutdown_langfuse():
    """Shutdown the global Langfuse client."""
    global _langfuse_client
    if _langfuse_client:
        _langfuse_client.shutdown()
        _langfuse_client = None


# ==================== Convenience Functions ====================

def trace_rag_query(query: str, metadata: Optional[Dict] = None) -> Optional[str]:
    """Create a trace for a RAG query."""
    langfuse = get_langfuse_client()
    return langfuse.create_trace(
        name="rag_query",
        input_data={"query": query},
        metadata=metadata or {},
        tags=["rag", "query"],
    )


def trace_document_ingestion(doc_id: str, metadata: Optional[Dict] = None) -> Optional[str]:
    """Create a trace for document ingestion."""
    langfuse = get_langfuse_client()
    return langfuse.create_trace(
        name="document_ingestion",
        metadata={"document_id": doc_id, **(metadata or {})},
        tags=["ingestion"],
    )


def log_user_feedback(trace_id: str, value: float, comment: Optional[str] = None):
    """Log user feedback for a trace."""
    langfuse = get_langfuse_client()
    langfuse.user_feedback(trace_id, value, comment)


def log_evaluation_score(trace_id: str, metric: str, value: float, comment: Optional[str] = None):
    """Log an evaluation metric score."""
    langfuse = get_langfuse_client()
    langfuse.score(trace_id=trace_id, name=metric, value=value, comment=comment)