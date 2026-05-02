"""Naive RAG — baseline пайплайн через LangChain.

Поток: запрос → embedding → cosine similarity top-k (ChromaDB) →
       конкатенация контекста с запросом → LLM → ответ.
"""

from app.core.config import TOP_K
from app.core.logger import logger
from app.generation.llm_client import LLMClient
from app.generation.prompts import get_estimate_prompts
from app.pipelines.base import PipelineResult, RAGPipeline
from app.retrieval.embedder import Embedder
from app.retrieval.vector_store import VectorStore


class NaiveRAGPipeline(RAGPipeline):
    """Naive RAG — простейший пайплайн без реранкинга и предобработки запроса.

    Args:
        embedder: Экземпляр Embedder.
        vector_store: Экземпляр VectorStore (проиндексированный).
        llm_client: Экземпляр LLMClient.
        top_k: Количество фрагментов для контекста.
    """

    name = "naive_rag"

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        llm_client: LLMClient,
        top_k: int | None = None,
    ) -> None:
        super().__init__()
        self._embedder = embedder
        self._store = vector_store
        self._llm = llm_client
        self._top_k = top_k or TOP_K

    def _run(self, query: str, *, output_format: str = "text") -> PipelineResult:
        """Naive RAG: поиск → конкатенация → генерация."""
        logger.info("NaiveRAG: запрос '%s', top_k=%d", query, self._top_k)

        # 1. Embedding запроса + поиск в ChromaDB
        query_vec = self._embedder.encode_query(query).tolist()
        search_results = self._store.search(query_vec, top_k=self._top_k)

        # 2. Формирование контекста
        context_parts: list[str] = []
        sources: list[dict] = []
        for r in search_results:
            context_parts.append(r.text)
            # distance → similarity для score (cosine distance: 0=identical)
            similarity = 1.0 - r.distance / 2.0
            sources.append(self._build_source(r.doc_id, r.text, similarity))

        context = "\n\n".join(context_parts)

        # 3. Генерация ответа через LLM (промпт зависит от формата)
        system, template = get_estimate_prompts(output_format)
        prompt = template.format(query=query, context=context)
        response = self._llm.generate(prompt=prompt, system_prompt=system)

        self._track_llm_call(response.prompt_tokens, response.completion_tokens)

        logger.info("NaiveRAG: ответ получен, %d токенов", response.total_tokens)

        return PipelineResult(
            answer=response.text, sources=sources,
            generation_prompt=prompt, generation_system=system,
        )
