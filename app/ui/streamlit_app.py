"""Streamlit web interface for RAG System for Construction Estimates."""

import logging
import sys
import warnings
from pathlib import Path

# Подавляем предупреждения transformers/zoedepth о недостающем torchvision
warnings.filterwarnings("ignore", message=".*torchvision.*")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
logging.getLogger("transformers.models.zoedepth").setLevel(logging.ERROR)

# Project root on sys.path so `app.*` imports work
# when running: streamlit run app/ui/streamlit_app.py
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from app.core.config import OPENROUTER_API_KEY
from app.core.exceptions import (
    CorpusError,
    EmbeddingError,
    LLMRateLimitError,
    LLMTimeoutError,
    VKRError,
    VectorStoreError,
)
from app.core.logger import logger
from app.generation.llm_client import LLMClient
from app.generation.output_formatter import OutputFormat, format_output
from app.pipelines.crag import CRAGPipeline
from app.pipelines.hyde_rag import HyDERAGPipeline
from app.pipelines.naive_rag import NaiveRAGPipeline
from app.processing.document_loader import load_corpus
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.embedder import Embedder
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore

# -- Constants -----------------------------------------------------

COLLECTION_NAME = "documents"

PIPELINES = {
    "Naive RAG": {
        "id": "naive_rag",
        "desc": "Базовый: запрос -> эмбеддинг -> top-k поиск -> LLM -> ответ. "
                "1 вызов LLM.",
    },
    "HyDE Advanced RAG": {
        "id": "hyde_rag",
        "desc": "HyDE: запрос -> гипотетический документ (LLM) -> гибридный поиск "
                "(dense + BM25) -> LLM-реранкинг -> постобработка -> LLM -> ответ.",
    },
    "CRAG (Corrective)": {
        "id": "crag",
        "desc": "CRAG: запрос -> гибридный поиск -> LLM-реранкинг -> оценка уверенности "
                "(LLM) -> корректирующие действия (декомпозиция / переформулирование) -> LLM -> ответ.",
    },
}

FORMATS = {
    "Текст": "text",
    "Таблица": "table",
    "Смета": "estimate",
}

EXAMPLE_QUERIES = [
    "Составь смету на материалы для заливки фундамента 50 кв.м",
    "Цены на трубы теплоизоляционные диаметр 42 мм",
    "Клапан обратный латунь 1/2 дюйма стоимость",
    "Смета на монтаж воздуховодов из оцинкованной стали",
]


# -- Cached resource loaders ---------------------------------------


@st.cache_resource(show_spinner="Загрузка модели эмбеддингов...")
def get_embedder() -> Embedder:
    return Embedder()


@st.cache_resource(show_spinner=False)
def get_vector_store() -> VectorStore:
    return VectorStore(collection_name=COLLECTION_NAME)


@st.cache_resource(show_spinner="Загрузка BM25-индекса...")
def get_bm25() -> BM25Retriever:
    docs = load_corpus()
    bm25 = BM25Retriever()
    bm25.index(docs)
    return bm25


@st.cache_resource(show_spinner=False)
def get_llm() -> LLMClient:
    return LLMClient()


@st.cache_resource(show_spinner=False)
def get_reranker(_llm: LLMClient) -> Reranker:
    return Reranker(llm_client=_llm)


# -- Pipeline builder ----------------------------------------------


def build_pipeline(pipeline_id: str):
    """Build a pipeline by id, initializing only needed components."""
    embedder = get_embedder()
    store = get_vector_store()
    llm = get_llm()

    if pipeline_id == "naive_rag":
        return NaiveRAGPipeline(
            embedder=embedder, vector_store=store, llm_client=llm,
        )

    # HyDE and CRAG need BM25 + Reranker
    bm25 = get_bm25()
    reranker = get_reranker(llm)

    if pipeline_id == "hyde_rag":
        return HyDERAGPipeline(
            embedder=embedder, vector_store=store,
            bm25_retriever=bm25, reranker=reranker, llm_client=llm,
        )

    return CRAGPipeline(
        embedder=embedder, vector_store=store,
        bm25_retriever=bm25, reranker=reranker, llm_client=llm,
    )


# -- Indexing ------------------------------------------------------


def index_corpus():
    """Index the full corpus into ChromaDB with a progress bar."""
    embedder = get_embedder()
    store = get_vector_store()

    docs = load_corpus()
    total = len(docs)
    batch_size = 128

    bar = st.progress(0, text=f"Индексация 0/{total}...")

    for i in range(0, total, batch_size):
        batch = docs[i : i + batch_size]
        texts = [d.text for d in batch]
        ids = [d.id for d in batch]
        metas = [d.metadata for d in batch]

        vectors = embedder.encode_documents(texts)
        store.add(
            ids=ids, documents=texts,
            embeddings=vectors.tolist(), metadatas=metas,
        )

        done = min(i + batch_size, total)
        bar.progress(done / total, text=f"Индексация {done}/{total}...")

    bar.progress(1.0, text=f"Готово! Проиндексировано {total} документов.")


# -- Display helpers -----------------------------------------------


def render_answer(result, output_format: str):
    """Render the pipeline result in the chosen format."""
    formatted = format_output(result.answer, output_format)

    if formatted.format == OutputFormat.TEXT:
        st.markdown(formatted.raw_text)

    elif formatted.format in (OutputFormat.TABLE, OutputFormat.ESTIMATE):
        if formatted.table is not None:
            st.dataframe(formatted.table, use_container_width=True, hide_index=True)
            if (
                formatted.format == OutputFormat.ESTIMATE
                and formatted.estimate_total > 0
            ):
                st.metric("ИТОГО", f"{formatted.estimate_total:,.2f} руб.")
        else:
            # Parsing failed, fall back to raw text
            st.markdown(formatted.raw_text)


def render_sources(sources: list[dict]):
    """Render retrieved sources inside an expander."""
    with st.expander(f"Использованные источники ({len(sources)})"):
        if not sources:
            st.info("Источники не найдены.")
            return

        for i, src in enumerate(sources, 1):
            col_id, col_score = st.columns([3, 1])
            col_id.markdown(f"**{i}. {src['doc_id']}**")
            col_score.markdown(f"релев.: `{src['score']:.4f}`")

            # Show truncated text
            text = src["text"]
            if len(text) > 500:
                text = text[:500] + "..."
            st.text(text)

            if i < len(sources):
                st.divider()


def render_metadata(metadata: dict):
    """Render execution metadata inside an expander."""
    with st.expander("Метаданные выполнения"):
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Пайплайн", metadata.get("pipeline", "-"))
        c2.metric("Время", f"{metadata.get('elapsed_seconds', 0):.1f} с")
        c3.metric("API-вызовы", metadata.get("api_calls", 0))
        c4.metric("Токены (вход)", f"{metadata.get('prompt_tokens', 0):,}")
        c5.metric("Токены (всего)", f"{metadata.get('total_tokens', 0):,}")


# ==================================================================
#  MAIN APP
# ==================================================================

st.set_page_config(
    page_title="RAG-система для строительных смет",
    layout="wide",
)

st.title("RAG-система для составления строительных смет")
st.caption(
    "Сравнительное исследование архитектур Naive RAG, HyDE и CRAG "
    "для автоматизированного формирования смет строительных материалов и работ"
)

# -- Sidebar -------------------------------------------------------

with st.sidebar:
    st.header("Параметры")

    pipeline_label = st.selectbox("Архитектура RAG", list(PIPELINES.keys()))
    pipeline_id = PIPELINES[pipeline_label]["id"]

    format_label = st.selectbox("Формат вывода", list(FORMATS.keys()))
    format_id = FORMATS[format_label]

    st.divider()
    st.info(PIPELINES[pipeline_label]["desc"])

    st.divider()
    st.caption("ВКР: Исследование RAG-систем")
    st.caption("НИУ ВШЭ МИЭМ | Маркин А.А.")

# -- Prerequisites check ------------------------------------------

# 1. API key
if not OPENROUTER_API_KEY:
    st.error(
        "**OPENROUTER_API_KEY не задан.**\n\n"
        "Создайте файл `.env` в корне проекта:\n"
        "```\nOPENROUTER_API_KEY=sk-or-v1-...\n```"
    )
    st.stop()

# 2. Embedding model + vector store
try:
    embedder = get_embedder()
    store = get_vector_store()
except EmbeddingError as e:
    st.error(f"**Ошибка модели эмбеддингов.** {e.user_message}")
    st.stop()
except VectorStoreError as e:
    st.error(f"**Ошибка векторной базы данных.** {e.user_message}")
    st.stop()
except VKRError as e:
    st.error(e.user_message)
    st.stop()
except Exception as e:
    logger.exception("Failed to initialize core components")
    st.error(
        "Непредвиденная ошибка при инициализации компонентов. "
        "Проверьте логи для подробностей."
    )
    st.stop()

# 3. Check if corpus is indexed
if store.count == 0:
    st.warning(
        f"**Коллекция `{COLLECTION_NAME}` пуста.** "
        "Проиндексируйте корпус перед выполнением запросов."
    )
    corpus_path = _PROJECT_ROOT / "data" / "corpus" / "corpus.json"
    if not corpus_path.exists():
        st.error(
            "Файл корпуса не найден: `data/corpus/corpus.json`.\n\n"
            "Сначала сгенерируйте корпус: `python tools/csv_to_corpus.py`."
        )
    elif st.button("Индексировать документы", type="primary"):
        try:
            index_corpus()
            st.success(f"Проиндексировано {store.count} документов.")
            # Clear cache so next access sees the updated count
            get_vector_store.clear()
            st.rerun()
        except CorpusError as e:
            st.error(f"**Ошибка корпуса.** {e.user_message}")
        except EmbeddingError as e:
            st.error(f"**Ошибка эмбеддингов.** {e.user_message}")
        except VectorStoreError as e:
            st.error(f"**Ошибка базы данных.** {e.user_message}")
        except VKRError as e:
            st.error(e.user_message)
        except Exception as e:
            logger.exception("Indexing error")
            st.error(
                "Непредвиденная ошибка при индексации. "
                "Проверьте логи для подробностей."
            )
    st.stop()

# Show doc count in sidebar
with st.sidebar:
    st.metric("Документов в БД", f"{store.count:,}")

# -- Query input ---------------------------------------------------

query = st.text_area(
    "Поисковый запрос",
    placeholder="Составь смету на материалы для заливки фундамента 50 кв.м",
    height=100,
    key="query_input",
)

# Example queries -- click to fill the text area
with st.expander("Примеры запросов"):
    for eq in EXAMPLE_QUERIES:
        if st.button(eq, key=f"ex_{hash(eq)}"):
            st.session_state["query_input"] = eq
            st.rerun()

# Generate button
run = st.button("Сгенерировать", type="primary")

# -- Processing ----------------------------------------------------

if run and query.strip():
    # -- Построение пайплайна (до спиннера) --
    try:
        pipeline = build_pipeline(pipeline_id)
    except VKRError as e:
        st.error(f"**Получена ошибка.** {e.user_message}")
        st.stop()
    except Exception as e:
        logger.exception("Failed to build pipeline '%s'", pipeline_id)
        st.error(
            "**Получена ошибка.** Не удалось создать пайплайн. "
            "Проверьте конфигурацию и логи для подробностей."
        )
        st.stop()

    # -- Обработка запроса (внутри спиннера) --
    # Ошибки ловим в переменную, чтобы показать ПОСЛЕ исчезновения спиннера.
    _result = None
    _error_msg = None

    with st.spinner("Обработка запроса..."):
        try:
            _result = pipeline.process(query.strip(), output_format=format_id)
        except LLMRateLimitError as e:
            _error_msg = (
                f"Превышен лимит запросов к LLM. {e.user_message} "
                "Подождите несколько минут и попробуйте снова, "
                "или смените модель / API-ключ."
            )
        except LLMTimeoutError as e:
            _error_msg = (
                f"Таймаут при обращении к LLM. {e.user_message} "
                "Попробуйте повторить запрос."
            )
        except VKRError as e:
            _error_msg = e.user_message
        except Exception:
            logger.exception("Unexpected pipeline error")
            _error_msg = (
                "Непредвиденная ошибка при обработке запроса. "
                "Попробуйте повторить или выберите другую архитектуру."
            )

    # Спиннер исчез — показываем результат или ошибку
    if _error_msg:
        st.error(f"**Получена ошибка.** {_error_msg}")
        st.stop()

    st.session_state["result"] = _result
    st.session_state["result_pipeline"] = pipeline_label

elif run and not query.strip():
    st.warning("Введите поисковый запрос.")

# -- Display result ------------------------------------------------

if "result" in st.session_state:
    result = st.session_state["result"]
    used_pipeline = st.session_state.get("result_pipeline", "")

    st.divider()
    st.success("Запрос выполнен успешно")
    st.subheader("Ответ")
    st.caption(f"Пайплайн: {used_pipeline}")

    # Always use current format selection (allows re-formatting without re-generating)
    render_answer(result, format_id)
    render_sources(result.sources)
    render_metadata(result.metadata)
