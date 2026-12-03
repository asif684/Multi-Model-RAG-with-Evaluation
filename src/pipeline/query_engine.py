"""Query engine for advanced RAG operations."""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import json

from retrieval.retriever import RetrievalResult
from generation.generator import GenerationResult
from config import config


@dataclass
class QueryPlan:
    """Plan for executing a complex query."""
    original_query: str
    sub_queries: List[str]
    strategy: str  # "decompose", "multi_hop", "hybrid"
    expected_modalities: List[str]


class QueryEngine:
    """Advanced query engine with query planning and decomposition."""

    def __init__(
        self,
        rag_pipeline=None,
        llm_generator=None,
    ):
        """
        Initialize query engine.

        Args:
            rag_pipeline: RAGPipeline instance
            llm_generator: LLM generator for query planning
        """
        self.rag_pipeline = rag_pipeline
        self.llm_generator = llm_generator

    def decompose_query(
        self,
        query: str,
        max_subqueries: int = 3,
    ) -> List[str]:
        """
        Decompose complex query into sub-queries.

        Args:
            query: Original query
            max_subqueries: Maximum number of sub-queries

        Returns:
            List of sub-queries
        """
        if not self.llm_generator:
            # Simple heuristic decomposition
            return self._heuristic_decompose(query, max_subqueries)

        prompt = f"""Decompose this complex question into {max_subqueries} simpler sub-questions that can be answered independently.
Focus on breaking down multi-part questions, comparisons, or questions requiring multiple facts.

Question: {query}

Return only the sub-questions, one per line, without numbering."""

        try:
            response = self.llm_generator.client.chat.completions.create(
                model=self.llm_generator.model,
                messages=[
                    {"role": "system", "content": "You are an expert at breaking down complex questions into simpler sub-questions."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=500,
            )

            subqueries = response.choices[0].message.content.strip().split('\n')
            return [q.strip() for q in subqueries if q.strip()][:max_subqueries]

        except Exception:
            return self._heuristic_decompose(query, max_subqueries)

    def _heuristic_decompose(self, query: str, max_subqueries: int) -> List[str]:
        """Simple heuristic query decomposition."""
        # Split on common conjunctions
        import re
        parts = re.split(r'\b(?:and|or|also|plus|additionally)\b', query, flags=re.IGNORECASE)
        subqueries = [p.strip() for p in parts if len(p.strip()) > 10]
        return subqueries[:max_subqueries] if subqueries else [query]

    def multi_hop_query(
        self,
        query: str,
        max_hops: int = 3,
    ) -> Dict[str, Any]:
        """
        Execute multi-hop reasoning query.

        Args:
            query: Original query
            max_hops: Maximum reasoning hops

        Returns:
            Dictionary with final answer and reasoning trace
        """
        if not self.rag_pipeline:
            raise ValueError("RAG pipeline required for multi-hop queries")

        reasoning_trace = []
        current_query = query
        accumulated_context = []

        for hop in range(max_hops):
            # Retrieve for current query
            results = self.rag_pipeline.retrieval_pipeline.retrieve(
                query=current_query,
                top_k=5,
            )

            reasoning_trace.append({
                "hop": hop + 1,
                "query": current_query,
                "num_results": len(results),
            })

            if not results:
                break

            # Add to accumulated context
            for r in results:
                accumulated_context.append({
                    "content": r.content,
                    "modality": r.modality,
                    "metadata": r.metadata,
                })

            # Generate intermediate answer
            if self.llm_generator:
                intermediate = self.llm_generator.generate(
                    query=current_query,
                    context_results=results,
                )

                # Decide next hop based on intermediate answer
                if "sufficient" in intermediate.answer.lower() or "complete" in intermediate.answer.lower():
                    break

                # For demo, just use original query for all hops
                # In practice, you'd generate follow-up queries

        # Final synthesis
        final_results = self.rag_pipeline.retrieval_pipeline.retrieve(
            query=query,
            top_k=10,
        )

        final_answer = self.llm_generator.generate(
            query=query,
            context_results=final_results,
        ) if self.llm_generator else GenerationResult(
            answer="Multi-hop reasoning requires LLM generator",
            citations=[],
            metadata={}
        )

        return {
            "answer": final_answer.answer,
            "citations": final_answer.citations,
            "reasoning_trace": reasoning_trace,
            "accumulated_context": accumulated_context,
        }

    def query_with_context(
        self,
        query: str,
        context_documents: List[str],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Query with additional context documents.

        Args:
            query: User query
            context_documents: Additional context to include
            top_k: Number of results

        Returns:
            Answer with combined context
        """
        if not self.rag_pipeline or not self.llm_generator:
            raise ValueError("RAG pipeline and generator required")

        # Retrieve from vector store
        vector_results = self.rag_pipeline.retrieval_pipeline.retrieve(
            query=query,
            top_k=top_k,
        )

        # Combine with provided context
        combined_results = list(vector_results)

        # Add provided context as pseudo-retrieval results
        from retrieval.retriever import RetrievalResult
        for i, doc in enumerate(context_documents):
            combined_results.append(RetrievalResult(
                id=f"context_{i}",
                score=1.0,
                content=doc,
                metadata={"source": "provided_context"},
                modality="text",
            ))

        # Generate answer with combined context
        gen_result = self.llm_generator.generate(
            query=query,
            context_results=combined_results,
        )

        return {
            "answer": gen_result.answer,
            "citations": gen_result.citations,
            "num_vector_results": len(vector_results),
            "num_provided_context": len(context_documents),
        }


def create_query_engine(**kwargs) -> QueryEngine:
    """Factory function to create QueryEngine."""
    return QueryEngine(**kwargs)