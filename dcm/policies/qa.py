"""
QA-Specific Policies (Q2-Q5): For retrieval-heavy multi-hop QA tasks.

Scenario: Multi-hop QA (e.g., 2WikiMultiHopQA)
Goal: Answer questions given potentially long evidence E, sometimes multi-hop.

Note: Q1 (Recency truncation) comes from base.py (A1_RecencyTruncate)
"""

import math
import re
from collections import Counter, defaultdict
from typing import Callable, Dict, List, Optional, Set, Union, Tuple

from .base import SegmentPolicy
from ..segments import ContextSegments, EvidenceChunk, extract_entities, RenderingMetadata
from ..tokenizer import count_tokens, truncate_to_tokens, keep_last_k_tokens


# ==============================================================================
# Q0: Raw Prompt (No Policy)
# ==============================================================================

class Q0_RawPrompt(SegmentPolicy):
    """
    Q0: Raw Prompt (Baseline)

    Renders the original prompt without any policy processing.
    Just uses system message, user query, and all evidence in order.

    Purpose: Baseline to compare against policy-based approaches.
    """

    name = "Q0_raw_prompt"
    description = "Original prompt without policy processing"

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # System message
        if segments.system:
            parts.append(f"[SYSTEM]\n{segments.system}\n\n")

        # User query
        parts.append(f"[USER QUERY]\n{segments.user_query}\n\n")

        # All evidence
        if segments.evidence:
            parts.append("[EVIDENCE]\n")
            for i, chunk in enumerate(segments.evidence, 1):
                parts.append(f"[{i}] {chunk.to_string()}\n")

        prompt = "".join(parts)

        # Truncate if over budget
        if count_tokens(prompt) > budget_tokens:
            prompt = truncate_to_tokens(prompt, budget_tokens)

        if return_metadata:
            metadata = RenderingMetadata(
                sections_used=["system", "user_query", "evidence"] if segments.evidence else ["system", "user_query"],
                total_tokens=count_tokens(prompt),
                budget_tokens=budget_tokens,
                truncated=count_tokens("".join(parts)) > budget_tokens
            )
            return prompt, metadata

        return prompt


# ==============================================================================
# Scoring Functions for Q2
# ==============================================================================

def create_bm25_scorer(k1: float = 1.5, b: float = 0.75) -> Callable[[str, str, Optional[List[str]]], float]:
    """
    Create a BM25 scorer for ranking evidence chunks.

    BM25 is a bag-of-words retrieval function that ranks documents based on query term frequency.

    Args:
        k1: Controls term frequency saturation (typical: 1.2-2.0)
        b: Controls length normalization (typical: 0.75)

    Returns:
        Scorer function (query, chunk, corpus) -> score

    Example:
        >>> bm25_scorer = create_bm25_scorer()
        >>> score = bm25_scorer("Who directed Inception?", chunk_text, all_chunks)
    """
    def bm25_score(query: str, chunk: str, corpus: Optional[List[str]] = None) -> float:
        """Score chunk relevance to query using BM25."""
        # Tokenize
        query_terms = [w.lower() for w in re.findall(r'\b\w+\b', query)]
        chunk_terms = [w.lower() for w in re.findall(r'\b\w+\b', chunk)]

        if not query_terms or not chunk_terms:
            return 0.0

        # If corpus provided, compute IDF; otherwise use simplified scoring
        if corpus and len(corpus) > 1:
            # Build document frequency
            df = defaultdict(int)
            avg_doc_len = 0
            for doc in corpus:
                doc_terms = set(w.lower() for w in re.findall(r'\b\w+\b', doc))
                avg_doc_len += len(doc_terms)
                for term in doc_terms:
                    df[term] += 1
            avg_doc_len /= len(corpus)

            # Compute BM25 score
            score = 0.0
            chunk_len = len(set(chunk_terms))

            for term in set(query_terms):
                if term not in chunk_terms:
                    continue

                # Term frequency in document
                tf = chunk_terms.count(term)

                # Inverse document frequency
                n_docs_with_term = df.get(term, 0)
                if n_docs_with_term == 0:
                    continue
                idf = math.log((len(corpus) - n_docs_with_term + 0.5) / (n_docs_with_term + 0.5) + 1.0)

                # BM25 formula
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * (chunk_len / avg_doc_len))
                score += idf * (numerator / denominator)

            return score
        else:
            # Simplified scoring without corpus (just TF)
            query_terms_set = set(query_terms)
            chunk_terms_counter = Counter(chunk_terms)

            score = 0.0
            for term in query_terms_set:
                if term in chunk_terms_counter:
                    tf = chunk_terms_counter[term]
                    score += tf / (tf + k1)

            return score / len(query_terms_set) if query_terms_set else 0.0

    return bm25_score


def create_embedding_scorer(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Callable[[str, str], float]:
    """
    Create an embedding-based semantic similarity scorer.

    Uses sentence transformers to compute cosine similarity between query and chunk embeddings.

    Args:
        model_name: HuggingFace model name for sentence embeddings

    Returns:
        Scorer function (query, chunk) -> similarity score [0, 1]

    Example:
        >>> embed_scorer = create_embedding_scorer()
        >>> score = embed_scorer("Who directed Inception?", chunk_text)
    """
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np

        model = SentenceTransformer(model_name)

        def embedding_score(query: str, chunk: str) -> float:
            """Score chunk relevance using embedding cosine similarity."""
            try:
                # Encode query and chunk
                query_emb = model.encode(query, convert_to_numpy=True)
                chunk_emb = model.encode(chunk, convert_to_numpy=True)

                # Compute cosine similarity
                dot_product = np.dot(query_emb, chunk_emb)
                query_norm = np.linalg.norm(query_emb)
                chunk_norm = np.linalg.norm(chunk_emb)

                if query_norm == 0 or chunk_norm == 0:
                    return 0.0

                similarity = dot_product / (query_norm * chunk_norm)

                # Normalize to [0, 1]
                return float((similarity + 1) / 2)

            except Exception as e:
                print(f"Warning: Embedding scoring failed: {e}")
                return 0.0

        return embedding_score

    except ImportError:
        print("Warning: sentence-transformers not installed. Falling back to keyword scorer.")
        print("Install with: pip install sentence-transformers")

        # Fallback to simple keyword overlap
        def fallback_scorer(query: str, chunk: str) -> float:
            query_words = set(re.findall(r'\b\w+\b', query.lower()))
            chunk_words = set(re.findall(r'\b\w+\b', chunk.lower()))

            if not query_words:
                return 0.0

            overlap = len(query_words & chunk_words)
            return overlap / len(query_words)

        return fallback_scorer


class Q2_FixedTopKEvidence(SegmentPolicy):
    """
    Q2: Fixed Top-K Evidence

    Keep top-k retrieved passages based on relevance score.
    Split evidence into chunks, score by similarity to question.

    Supports three scoring methods:
    1. Keyword overlap (default, fast)
    2. BM25 (better ranking, moderate speed)
    3. Embedding similarity (best semantic matching, slower)

    Purpose: Standard retrieval baseline. Shows value of ranking.
    """

    name = "Q2_fixed_topk"
    description = "Keep top-k retrieved passages"

    def __init__(
        self,
        top_k: int = 5,
        chunk_size: int = 200,  # tokens per chunk
        scorer: Optional[Callable[[str, str], float]] = None,
        scoring_method: str = "keyword",  # "keyword", "bm25", or "embedding"
    ):
        """
        Args:
            top_k: Number of chunks to keep
            chunk_size: Target tokens per chunk
            scorer: Optional custom scoring function (query, chunk) -> score
            scoring_method: Scoring method to use ("keyword", "bm25", "embedding")
        """
        self.top_k = top_k
        self.chunk_size = chunk_size

        if scorer is not None:
            self.scorer = scorer
        elif scoring_method == "bm25":
            self.scorer = create_bm25_scorer()
            self._use_corpus_scoring = True
        elif scoring_method == "embedding":
            self.scorer = create_embedding_scorer()
            self._use_corpus_scoring = False
        else:  # keyword (default)
            self.scorer = self._default_scorer
            self._use_corpus_scoring = False

    def _default_scorer(self, query: str, chunk: str) -> float:
        """
        Simple keyword overlap scorer (fast, no dependencies).

        This is the default baseline. For production, consider:
        - BM25: Better term weighting and length normalization
        - Embeddings: Semantic similarity, handles synonyms
        """
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        chunk_words = set(re.findall(r'\b\w+\b', chunk.lower()))

        # Remove stopwords
        stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                     'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                     'would', 'could', 'should', 'may', 'might', 'must', 'shall',
                     'of', 'in', 'to', 'for', 'with', 'on', 'at', 'by', 'from',
                     'and', 'or', 'but', 'if', 'then', 'else', 'when', 'where',
                     'what', 'which', 'who', 'how', 'why', 'this', 'that', 'these',
                     'those', 'it', 'its'}

        query_words = query_words - stopwords
        chunk_words = chunk_words - stopwords

        if not query_words:
            return 0.0

        overlap = len(query_words & chunk_words)
        return overlap / len(query_words)

    def _split_into_chunks(self, evidence: List[EvidenceChunk]) -> List[EvidenceChunk]:
        """Split evidence into smaller chunks."""
        chunks = []
        for e in evidence:
            text = e.to_string()
            tokens = count_tokens(text)

            if tokens <= self.chunk_size:
                chunks.append(e)
            else:
                # Split by paragraphs or sentences
                paragraphs = text.split('\n\n')
                current_chunk = ""
                for para in paragraphs:
                    if count_tokens(current_chunk + para) <= self.chunk_size:
                        current_chunk += para + "\n\n"
                    else:
                        if current_chunk.strip():
                            chunks.append(EvidenceChunk(
                                text=current_chunk.strip(),
                                source=e.source,
                            ))
                        current_chunk = para + "\n\n"
                if current_chunk.strip():
                    chunks.append(EvidenceChunk(
                        text=current_chunk.strip(),
                        source=e.source,
                    ))

        return chunks

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Pinned segments
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        if not segments.evidence:
            prompt = truncate_to_tokens("".join(parts), budget_tokens)

            if return_metadata:
                metadata = self._compute_metadata(segments, prompt, budget_tokens)
                return prompt, metadata

            return prompt

        # Split and score chunks
        chunks = self._split_into_chunks(segments.evidence)

        # For BM25, pass the full corpus
        if hasattr(self, '_use_corpus_scoring') and self._use_corpus_scoring:
            corpus = [c.to_string() for c in chunks]
            scored_chunks = [
                (self.scorer(segments.user_query, c.to_string(), corpus), c)
                for c in chunks
            ]
        else:
            scored_chunks = [
                (self.scorer(segments.user_query, c.to_string()), c)
                for c in chunks
            ]
        scored_chunks.sort(reverse=True, key=lambda x: x[0])

        # Select top-k chunks that fit budget
        selected = []
        tokens_used = 0
        for score, chunk in scored_chunks[:self.top_k * 2]:  # Consider more for fitting
            chunk_tokens = count_tokens(chunk.to_string())
            if tokens_used + chunk_tokens <= remaining:
                selected.append(chunk)
                tokens_used += chunk_tokens
            if len(selected) >= self.top_k:
                break

        if selected:
            parts.append(segments.render_evidence(selected))


        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


class Q3_EntityPinning(SegmentPolicy):
    """
    Q3: Entity Pinning (Line-Level Matching)

    Pin LINES containing question entities with scoring.
    Works at granular line level and scores by entity density.

    Key differences from Q4:
    - LINE-level granularity (not passage-level)
    - Scores lines by entity density (multi-hop connections)
    - Extracts entities from BOTH query AND evidence (finds bridging entities)
    - Selects highest-scoring lines across all evidence

    Purpose: Targets multi-hop "carry the key entity forward" problems.
    Best for questions requiring entity bridging across multiple passages.
    """

    name = "Q3_entity_pinning"
    description = "Pin high-density entity lines (multi-hop aware)"

    def __init__(
        self,
        max_pinned_lines: int = 30,
        recency_ratio: float = 0.3,
        use_llm_extraction: bool = False,
        llm_backend: Optional[any] = None,
    ):
        """
        Args:
            max_pinned_lines: Maximum lines to pin
            recency_ratio: Ratio of budget for recency context
            use_llm_extraction: Use LLM for entity extraction (better quality)
            llm_backend: LLM backend for extraction
        """
        self.max_pinned_lines = max_pinned_lines
        self.recency_ratio = recency_ratio
        self.use_llm_extraction = use_llm_extraction
        self.llm_backend = llm_backend

        # Initialize LLM processor if available
        self.llm_processor = None
        if use_llm_extraction and llm_backend is not None:
            try:
                from ..llm_processing import LLMProcessor
                self.llm_processor = LLMProcessor(
                    llm_backend,
                    fallback_to_regex=True,  # Enable fallback after retries
                    max_retries=5,  # Retry throttling errors 5 times
                    retry_delay=2.0,  # Start with 2s delay
                    max_processing_tokens=800,  # Allow longer entity lists (increased from 500)
                )
            except Exception as e:
                print(f"Warning: Could not initialize LLM processor: {e}")
                print("Falling back to regex-based extraction.")

    def _score_line(self, line: str, query_entities: Set[str], evidence_entities: Set[str]) -> float:
        """
        Score a line by entity density.

        Higher scores for lines containing:
        - Multiple query entities (direct relevance)
        - Bridging entities (entities in both query context and evidence)
        """
        line_lower = line.lower()

        # Count query entities in line
        query_matches = sum(1 for ent in query_entities if ent.lower() in line_lower)

        # Count bridging entities (evidence entities that could connect to query)
        bridge_matches = sum(1 for ent in evidence_entities if ent.lower() in line_lower)

        # Weight query entities higher (direct relevance)
        score = query_matches * 2.0 + bridge_matches * 0.5

        # Bonus for lines with multiple entities (likely key facts)
        if query_matches + bridge_matches >= 3:
            score *= 1.5

        return score

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Pinned segments
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        pinned_budget = int(remaining * (1 - self.recency_ratio))
        recency_budget = remaining - pinned_budget

        if not segments.evidence:
            prompt = truncate_to_tokens("".join(parts), budget_tokens)

            if return_metadata:
                metadata = self._compute_metadata(segments, prompt, budget_tokens)
                return prompt, metadata

            return prompt

        # Extract entities from query AND evidence (for multi-hop bridging)
        if self.llm_processor is not None:
            # Use LLM-based extraction
            query_entities = set(self.llm_processor.extract_entities(segments.user_query, top_k=20))
            all_evidence_text = "\n".join(e.to_string() for e in segments.evidence)
            evidence_entities = set(self.llm_processor.extract_entities(all_evidence_text, top_k=50))
        else:
            # Use regex-based extraction (fallback)
            query_entities = set(extract_entities(segments.user_query, top_k=20))
            all_evidence_text = "\n".join(e.to_string() for e in segments.evidence)
            evidence_entities = set(extract_entities(all_evidence_text, top_k=50))

        # Score all lines by entity density
        scored_lines = []
        for chunk in segments.evidence:
            for line in chunk.to_string().split('\n'):
                if line.strip():  # Skip empty lines
                    score = self._score_line(line, query_entities, evidence_entities)
                    if score > 0:  # Only keep lines with entities
                        scored_lines.append((score, line))

        # Sort by score and select top lines
        scored_lines.sort(reverse=True, key=lambda x: x[0])

        # Collect top-scoring lines within budget
        pinned_lines = []
        tokens_used = 0
        for score, line in scored_lines:
            line_tokens = count_tokens(line)
            if tokens_used + line_tokens <= pinned_budget and len(pinned_lines) < self.max_pinned_lines:
                pinned_lines.append(line)
                tokens_used += line_tokens
            if len(pinned_lines) >= self.max_pinned_lines:
                break

        if pinned_lines:
            pinned_text = "\n".join(pinned_lines)
            parts.append("[EVIDENCE]\n" + pinned_text + "\n")

        # Add recency - exclude pinned lines to avoid overlap
        # Build a set of pinned lines for efficient lookup
        pinned_lines_set = set(pinned_lines)

        # Collect non-pinned lines for recency
        non_pinned_lines = []
        for chunk in segments.evidence:
            for line in chunk.to_string().split('\n'):
                if line.strip() and line not in pinned_lines_set:
                    non_pinned_lines.append(line)

        # Take last k tokens from non-pinned content
        non_pinned_text = "\n".join(non_pinned_lines)
        recency_text = keep_last_k_tokens(non_pinned_text, recency_budget)
        if recency_text.strip():
            parts.append("[CONTEXT]\n" + recency_text + "\n")


        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


class Q4_HybridPinRecency(SegmentPolicy):
    """
    Q4: Hybrid Pin + Recency (Passage-Level Matching)

    Pin full PASSAGES containing query entities, fill rest with recent evidence.
    Works at coarse passage level for better coherence.

    Key differences from Q3:
    - PASSAGE-level granularity (preserves context)
    - Binary matching (passage contains entity or not)
    - Uses ONLY query entities (not evidence entities)
    - Maintains passage coherence (full chunks, not fragmented lines)

    Purpose: Balances targeted retention with comprehensive context.
    Best for questions where full passage context is important.
    """

    name = "Q4_hybrid_pin_recency"
    description = "Pin entity passages, fill with recent evidence"

    def __init__(
        self,
        pin_ratio: float = 0.5,
        use_llm_extraction: bool = False,
        llm_backend: Optional[any] = None,
    ):
        """
        Args:
            pin_ratio: Ratio of budget for pinned entity passages (rest for recency)
            use_llm_extraction: Use LLM for entity extraction (better quality)
            llm_backend: LLM backend for extraction
        """
        self.pin_ratio = pin_ratio
        self.use_llm_extraction = use_llm_extraction
        self.llm_backend = llm_backend

        # Initialize LLM processor if available
        self.llm_processor = None
        if use_llm_extraction and llm_backend is not None:
            try:
                from ..llm_processing import LLMProcessor
                self.llm_processor = LLMProcessor(
                    llm_backend,
                    fallback_to_regex=True,  # Enable fallback after retries
                    max_retries=5,  # Retry throttling errors 5 times
                    retry_delay=2.0,  # Start with 2s delay
                    max_processing_tokens=800,  # Allow longer entity lists (increased from 500)
                )
            except Exception as e:
                print(f"Warning: Could not initialize LLM processor: {e}")
                print("Falling back to regex-based extraction.")

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Pinned segments
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        pin_budget = int(remaining * self.pin_ratio)
        recency_budget = remaining - pin_budget

        if not segments.evidence:
            prompt = truncate_to_tokens("".join(parts), budget_tokens)

            if return_metadata:
                metadata = self._compute_metadata(segments, prompt, budget_tokens)
                return prompt, metadata

            return prompt

        # Extract entities from question
        if self.llm_processor is not None:
            # Use LLM-based extraction
            query_entities = set(self.llm_processor.extract_entities(segments.user_query, top_k=20))
        else:
            # Use regex-based extraction (fallback)
            query_entities = set(extract_entities(segments.user_query, top_k=20))

        # Find passages containing these entities
        entity_passages = []
        other_passages = []

        for chunk in segments.evidence:
            chunk_text = chunk.to_string()
            if any(ent.lower() in chunk_text.lower() for ent in query_entities):
                entity_passages.append(chunk)
            else:
                other_passages.append(chunk)

        # Pin entity passages (up to pin_budget)
        pinned_text_parts = []
        pinned_chunks = []
        tokens_used = 0
        for chunk in entity_passages:
            chunk_text = chunk.to_string()
            chunk_tokens = count_tokens(chunk_text)
            if tokens_used + chunk_tokens <= pin_budget:
                pinned_text_parts.append(chunk_text)
                pinned_chunks.append(chunk)
                tokens_used += chunk_tokens

        if pinned_text_parts:
            pinned_text = truncate_to_tokens("\n\n".join(pinned_text_parts), pin_budget)
            parts.append("[EVIDENCE]\n" + pinned_text + "\n")

        # Fill with recency from non-pinned evidence to avoid overlap
        non_pinned_chunks = [chunk for chunk in segments.evidence if chunk not in pinned_chunks]
        non_pinned_text = "\n\n".join(e.to_string() for e in non_pinned_chunks)
        recency_text = keep_last_k_tokens(non_pinned_text, recency_budget)

        if recency_text.strip():
            parts.append("[CONTEXT]\n" + recency_text + "\n")


        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


class Q5_EvidenceSummarization(SegmentPolicy):
    """
    Q5: Evidence Summarization

    Summarize older passages, keep recent ones verbatim.
    Trades detail for coverage.

    Supports two modes:
    1. Extractive (default): Fast, no LLM calls, keeps first + last sentences
    2. LLM-based: Better quality, slower, requires LLM backend

    Purpose: Tests compression vs loss trade-off.
    """

    name = "Q5_evidence_summarization"
    description = "Summarize older passages, keep recent verbatim"

    def __init__(
        self,
        verbatim_last_k: int = 2,
        summary_ratio: float = 0.3,
        use_llm_summarization: bool = False,
        llm_backend: Optional[any] = None,
        max_summary_tokens: int = 50,
    ):
        """
        Args:
            verbatim_last_k: Number of most recent passages to keep verbatim
            summary_ratio: Ratio of tokens for summary vs verbatim
            use_llm_summarization: Enable LLM-based summarization (production mode)
            llm_backend: LLM backend for summarization
            max_summary_tokens: Max tokens per summary (for LLM mode)
        """
        self.verbatim_last_k = verbatim_last_k
        self.summary_ratio = summary_ratio
        self.use_llm_summarization = use_llm_summarization
        self.llm_backend = llm_backend
        self.max_summary_tokens = max_summary_tokens

        # Initialize LLM processor if available
        self.llm_processor = None
        if use_llm_summarization and llm_backend is not None:
            try:
                from ..llm_processing import LLMProcessor
                self.llm_processor = LLMProcessor(
                    llm_backend,
                    fallback_to_regex=True,  # Enable fallback after retries
                    max_retries=5,  # Retry throttling errors 5 times
                    retry_delay=2.0,  # Start with 2s delay
                    max_processing_tokens=800,  # Allow longer entity lists (increased from 500)
                )
            except Exception as e:
                print(f"Warning: Could not initialize LLM processor: {e}")
                print("Falling back to extractive summarization.")

    def _compress_passage_extractive(self, passage: str) -> str:
        """
        Create extractive summary (fast, no LLM calls).

        Keeps first and last sentences, which typically contain:
        - First: Topic sentence
        - Last: Conclusion or key fact
        """
        sentences = [s.strip() for s in passage.split('.') if s.strip()]
        if len(sentences) <= 2:
            return passage

        # Keep first sentence (usually topic) and last (usually conclusion)
        summary = sentences[0] + '. ' + sentences[-1] + '.'

        # If still too long, truncate
        if len(summary) > len(passage) * 0.5:
            summary = summary[:int(len(passage) * 0.5)] + "..."

        return summary

    def _compress_passage_llm(self, passage: str) -> str:
        """
        Create LLM-based summary (better quality, slower).

        Uses LLMProcessor to generate concise summaries preserving key facts.
        """
        try:
            # Use LLMProcessor for summarization
            summary = self.llm_processor.summarize_qa(
                passage,
                max_tokens=self.max_summary_tokens,
            )

            # Clean up
            summary = summary.strip()

            # Fallback to extractive if LLM fails
            if not summary or len(summary) > len(passage):
                return self._compress_passage_extractive(passage)

            return summary

        except Exception as e:
            print(f"Warning: LLM summarization failed: {e}. Using extractive fallback.")
            return self._compress_passage_extractive(passage)

    def _compress_passage(self, passage: str) -> str:
        """
        Create compact summary of a passage.

        Routes to extractive or LLM-based summarization based on configuration.
        """
        if self.use_llm_summarization and self.llm_processor is not None:
            return self._compress_passage_llm(passage)
        else:
            return self._compress_passage_extractive(passage)

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Pinned segments
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        if not segments.evidence:
            prompt = truncate_to_tokens("".join(parts), budget_tokens)

            if return_metadata:
                metadata = self._compute_metadata(segments, prompt, budget_tokens)
                return prompt, metadata

            return prompt

        # Split evidence into older (to summarize) and recent (verbatim)
        if len(segments.evidence) > self.verbatim_last_k:
            older_evidence = segments.evidence[:-self.verbatim_last_k]
            recent_evidence = segments.evidence[-self.verbatim_last_k:]
        else:
            older_evidence = []
            recent_evidence = segments.evidence

        summary_budget = int(remaining * self.summary_ratio)
        verbatim_budget = remaining - summary_budget

        # Summarize older evidence
        if older_evidence:
            summary_lines = ["[EVIDENCE]"]
            for chunk in older_evidence:
                compressed = self._compress_passage(chunk.to_string())
                summary_lines.append(f"- {compressed}")

            summary_text = truncate_to_tokens("\n".join(summary_lines), summary_budget)
            parts.append(summary_text + "\n")

        # Verbatim recent evidence
        if recent_evidence:
            verbatim_parts = []
            tokens_used = 0
            for chunk in recent_evidence:
                chunk_text = chunk.to_string()
                chunk_tokens = count_tokens(chunk_text)
                if tokens_used + chunk_tokens <= verbatim_budget:
                    verbatim_parts.append(chunk_text)
                    tokens_used += chunk_tokens

            if verbatim_parts:
                verbatim_text = "\n\n".join(verbatim_parts)
                verbatim_text = truncate_to_tokens(verbatim_text, verbatim_budget)
                parts.append("[CONTEXT]\n" + verbatim_text + "\n")


        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


class Q7_DedupAntiDistractor(SegmentPolicy):
    """
    Q7: De-dup + Anti-Distractor

    Remove duplicate or near-duplicate evidence chunks; keep diversity.
    Helps validate "more context can hurt" due to distractors.
    """

    name = "Q7_dedup"
    description = "Remove duplicate chunks, maximize diversity"

    def __init__(
        self,
        similarity_threshold: float = 0.7,
        max_chunks: int = 10,
    ):
        self.similarity_threshold = similarity_threshold
        self.max_chunks = max_chunks

    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """Compute Jaccard similarity between two texts."""
        words1 = set(re.findall(r'\b\w+\b', text1.lower()))
        words2 = set(re.findall(r'\b\w+\b', text2.lower()))

        if not words1 or not words2:
            return 0.0

        intersection = len(words1 & words2)
        union = len(words1 | words2)

        return intersection / union if union > 0 else 0.0

    def _is_distractor(self, chunk: str, query: str) -> bool:
        """
        Heuristic check if chunk might be a distractor.

        A distractor often mentions similar entities but in irrelevant context.
        """
        query_entities = set(extract_entities(query, top_k=10))
        chunk_entities = set(extract_entities(chunk, top_k=10))

        # If very few query entities appear, might be distractor
        overlap = len(query_entities & chunk_entities)
        if overlap == 0:
            return True

        # If chunk is very long but has few query entities, might be distractor
        chunk_tokens = count_tokens(chunk)
        if chunk_tokens > 200 and overlap < 2:
            return True

        return False

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Pinned segments
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        if not segments.evidence:
            prompt = truncate_to_tokens("".join(parts), budget_tokens)

            if return_metadata:
                metadata = self._compute_metadata(segments, prompt, budget_tokens)
                return prompt, metadata

            return prompt

        # Filter out distractors
        relevant_chunks = [
            e for e in segments.evidence
            if not self._is_distractor(e.to_string(), segments.user_query)
        ]

        if not relevant_chunks:
            relevant_chunks = segments.evidence  # Fallback

        # Deduplicate
        unique_chunks: List[EvidenceChunk] = []
        for chunk in relevant_chunks:
            is_duplicate = False
            for existing in unique_chunks:
                if self._jaccard_similarity(chunk.to_string(), existing.to_string()) > self.similarity_threshold:
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_chunks.append(chunk)

        # Select chunks that fit budget, prioritize diversity
        selected: List[EvidenceChunk] = []
        tokens_used = 0

        for chunk in unique_chunks[:self.max_chunks]:
            chunk_tokens = count_tokens(chunk.to_string())
            if tokens_used + chunk_tokens <= remaining:
                selected.append(chunk)
                tokens_used += chunk_tokens

        if selected:
            parts.append(segments.render_evidence(selected))


        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


def get_qa_policies(
    scoring_method: str = "embedding",
    use_llm_processing: bool = False,
    llm_backend: Optional[any] = None,
) -> Dict[str, SegmentPolicy]:
    """
    Get QA-specific policies (Q2-Q5) for Multi-hop QA.

    Policies:
    - Q2: Fixed top-k evidence (retrieval baseline)
    - Q3: Entity pinning (multi-hop support)
    - Q4: Hybrid pin + recency (balanced approach)
    - Q5: Evidence summarization (compression)

    Note: Q1 (Recency truncation) comes from base.py (A1_RecencyTruncate)

    Args:
        scoring_method: Scoring method for Q2 ("keyword", "bm25", "embedding")
        use_llm_processing: Enable LLM-based extraction/summarization
        llm_backend: LLM backend for processing (required if use_llm_processing=True)

    Returns:
        Dict mapping policy names to policy instances
    """
    policies = {
        "Q2_fixed_topk": Q2_FixedTopKEvidence(scoring_method=scoring_method),
    }

    # Q3 with LLM entity extraction
    # Q4 with LLM entity extraction
    # Q5 with LLM summarization
    if use_llm_processing and llm_backend is not None:
        # policies["Q3_entity_pinning"] = Q3_EntityPinning(
        #     use_llm_extraction=True,
        #     llm_backend=llm_backend,
        # )
        policies["Q4_hybrid_pin_recency"] = Q4_HybridPinRecency(
            use_llm_extraction=True,
            llm_backend=llm_backend,
        )
        policies["Q5_evidence_summarization"] = Q5_EvidenceSummarization(
            use_llm_summarization=True,
            llm_backend=llm_backend,
        )
    else:
        # policies["Q3_entity_pinning"] = Q3_EntityPinning()
        policies["Q4_hybrid_pin_recency"] = Q4_HybridPinRecency()
        policies["Q5_evidence_summarization"] = Q5_EvidenceSummarization()


    return policies
