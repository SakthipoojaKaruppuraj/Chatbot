import math
import time
from copy import deepcopy
from pathlib import Path

from backend.config import logger
from backend.numeric_utils import parse_price_value
from backend.retrieval_systems import (
    QueryProcessor,
    SemanticSearcher,
    MetadataRetriever,
    ContextBuilder
)

from backend.retrieval_systems.query_rewriter import (
    ConversationalQueryRewriter
)

from backend.retrieval_systems.structured_retriever import (
    StructuredRetriever
)

from backend.memory import ConversationMemory
from backend.llm import generate_chatbot_response

from backend.retrieval_systems.answerability_validator import (
    AnswerabilityValidator
)

from backend.retrieval_systems.category_searcher import CategorySearcher
from backend.retrieval_systems.category_selector import CategorySelector

from backend.cache.retrieval_cache import RetrievalCache
from backend.retrieval_systems.semantic_search import INDEX_PATH

from backend.rag_integrity import verify_manifest


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

REQUIRED_FILES = [
    DATA_DIR / "bge_product_index.faiss",
    DATA_DIR / "metadata_offsets.npy",
    DATA_DIR / "embedding_metadata.jsonl"
]


class ProductChatbot:

    def __init__(self):

        print("\nInitializing Product Chatbot...")

        self.check_required_files()

        print("\nLoading retrieval components...")

        self.query_processor = QueryProcessor()
        self.category_searcher = CategorySearcher(self.query_processor)
        self.category_selector = CategorySelector()
        self.semantic_searcher = SemanticSearcher()
        self.retrieval_cache = RetrievalCache(
            max_size=100,
            ttl_seconds=1800
        )
        self.metadata_retriever = MetadataRetriever()
        self.context_builder = ContextBuilder()

        print("\nLoading structured product dataset...")

        self.structured_retriever = StructuredRetriever()
        print("\nInitializing conversational query analyzer...")

        self.query_rewriter = ConversationalQueryRewriter()
        self.answerability_validator = AnswerabilityValidator()

        print("\nInitializing conversation memory...")

        self.memory = ConversationMemory(max_turns=5)

        print("\nProduct Chatbot initialized successfully!")

    @staticmethod
    def check_required_files():

        print("\nChecking existing project files...")

        missing_files = []

        for file_path in REQUIRED_FILES:

            if file_path.exists():
                print(f"[FOUND] {file_path.name}")
            else:
                print(f"[MISSING] {file_path.name}")
                missing_files.append(file_path)

        if missing_files:

            missing_names = "\n".join(
                str(path) for path in missing_files
            )

            raise FileNotFoundError(
                "\nRequired generated files are missing:\n"
                f"{missing_names}\n"
                "Please run the corresponding preparation "
                "or indexing stage manually."
            )

        print("\nAll required files are available!")
        
        print("\nVerifying RAG data integrity...")

        verify_manifest()

    @staticmethod
    def _safe_float(value, default=0.0):

        try:

            if value is None:
                return default

            if isinstance(value, str):

                value = value.replace(",", "").strip()

                if not value:
                    return default

            number = float(value)

            if not math.isfinite(number):
                return default

            return number

        except (ValueError, TypeError):
            return default

    
    @staticmethod
    def _truncate_text(text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        suffix = "... [truncated]"
        if max_chars <= len(suffix):
            return text[:max_chars]
        return text[: max_chars - len(suffix)].rstrip() + suffix

    @staticmethod
    def _format_product_entries(products):
        context_builder = ContextBuilder()
        max_field_chars = 600
        max_entry_chars = 1800
        max_total_chars = 24000
        entries = []
        total_chars = 0

        for index, product in enumerate(products, start=1):
            data = context_builder._get_product_data(product)
            lines = [
                f"{index}. {data.get('title', 'Unknown')}",
                f"Category: {data.get('main_category', 'Unknown')}",
                f"Rating: {data.get('average_rating', 'Unknown')}",
                f"Number of Ratings: {data.get('rating_number', 'Unknown')}",
                f"Price: {data.get('price', 'Unavailable')}",
                f"Brand/Store: {data.get('store', 'Unknown')}",
            ]

            categories = data.get("categories")
            if categories:
                cat_text = ProductChatbot._truncate_text(
                    context_builder._format_value(categories),
                    max_field_chars,
                )
                lines.append(f"Categories: {cat_text}")

            entry_text = "\n".join(lines)
            remaining_total = max_total_chars - total_chars

            if remaining_total > len(entry_text):
                additional_metadata = context_builder._get_additional_metadata(data)
                for key, value in additional_metadata.items():
                    label = key.replace("_", " ").title()
                    formatted_val = ProductChatbot._truncate_text(
                        context_builder._format_value(value),
                        max_field_chars,
                    )
                    candidate_line = f"{label}: {formatted_val}"
                    projected_len = len(entry_text) + 1 + len(candidate_line)
                    if projected_len > max_entry_chars:
                        break
                    if projected_len > remaining_total:
                        break
                    entry_text += "\n" + candidate_line

            entries.append(entry_text)
            total_chars += len(entry_text) + 2

        return "\n\n".join(entries) + "\n\n"

    @staticmethod
    def _build_filter_context(
        products,
        total_matches,
        validated_count
    ):

        if not products:

            return (
                "No products could be verified as satisfying "
                "the requested filters. Do not recommend any "
                "product as a confirmed match.\n"
                f"Semantic candidate matches before validation: "
                f"{total_matches}"
            )

        context = (
            "Products matching the user's explicit filters:\n\n"
            + ProductChatbot._format_product_entries(products)
        )

        context += (
            f"Semantic candidate matches before validation: "
            f"{total_matches}\n"
            f"Products remaining after validation: {validated_count}\n"
            f"Products shown below: {len(products)}\n\n"
            "Only recommend products included in the product list above. "
            "Do not invent product details."
        )

        return context

    @staticmethod
    def _build_product_context(products):

        if not products:
            return (
                "No products were retrieved for this search. "
                "Do not use products mentioned in conversation history "
                "as if they were retrieved results."
            )

        context = (
            "Retrieved products relevant to the latest query:\n\n"
            + ProductChatbot._format_product_entries(products)
        )

        context += (
            "These are the products retrieved for the latest query. "
            "Recommend only products in this list. Do not invent "
            "products or missing product details."
        )

        return context

    
    def retrieve(
        self,
        user_query,
        top_k=5,
        semantic_description=None,
        allowed_vector_ids=None,
        category_scope=None,
        repeat_context=None,
    ):

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("Query cannot be empty.")

        retrieval_start = time.perf_counter()

        semantic_query = (
            semantic_description.strip()
            if isinstance(semantic_description, str)
            and semantic_description.strip()
            else user_query
        )

        # Cache version based on all semantic retrieval data files.
        retrieval_files = (
            INDEX_PATH,
            DATA_DIR / "embedding_metadata.jsonl",
            DATA_DIR / "metadata_offsets.npy"
        )

        file_versions = []

        for file_path in retrieval_files:
            file_stat = file_path.stat()

            file_versions.append(
                f"{file_stat.st_size}:{file_stat.st_mtime_ns}"
            )

        index_version = (
            "|".join(file_versions)
            + f"|{self.semantic_searcher.index.ntotal}"
        )

        candidate_k = min(
            max(top_k * 5, 25),
            self.semantic_searcher.index.ntotal
        )

        cache_key = self.retrieval_cache.create_key(
            semantic_query=semantic_query,
            top_k=candidate_k,
            index_version=index_version,
            allowed_vector_ids=allowed_vector_ids,
            category_scope=category_scope,
        )

        alias_key = None
        if isinstance(repeat_context, dict) and not repeat_context.get(
            "uses_previous_products", False
        ):
            alias_key = self.retrieval_cache.create_repeat_query_key(
                user_query=repeat_context.get("user_query"),
                top_k=candidate_k,
                index_version=index_version,
                intent_type=repeat_context.get("intent_type"),
                filters=repeat_context.get("filters"),
                allowed_vector_ids=allowed_vector_ids,
                category_scope=category_scope,
                uses_previous_products=bool(
                    repeat_context.get("uses_previous_products", False)
                ),
                ranking_preference=repeat_context.get(
                    "ranking_preference", "RECOMMENDED"
                ),
            )

        scoped_count_label = (
            len(allowed_vector_ids)
            if allowed_vector_ids is not None
            else "ALL"
        )
        logger.info(
            "Retrieval started | key=%s | candidate_k=%d | category_scope=%s | scoped_vectors=%s",
            cache_key[:12],
            candidate_k,
            category_scope or "ALL",
            scoped_count_label,
        )

        try:
            # Step 1: Check retrieval cache.
            cache_lookup_start = time.perf_counter()
            cached_result = self.retrieval_cache.get(
                cache_key,
                alias_key=alias_key,
            )
            cache_lookup_ms = (time.perf_counter() - cache_lookup_start) * 1000
            logger.info(
                "Performance | stage=retrieval_cache_lookup | duration_ms=%.2f | status=%s | key=%s",
                cache_lookup_ms,
                "HIT" if cached_result is not None else "MISS",
                cache_key[:12],
            )

            if cached_result is not None:
                logger.info(
                    "Performance | stage=retrieval_embedding | duration_ms=0.00 | status=SKIPPED | reason=cache_hit"
                )
                logger.info(
                    "Performance | stage=retrieval_faiss_search | duration_ms=0.00 | status=SKIPPED | reason=cache_hit"
                )
                logger.info(
                    "Performance | stage=retrieval_metadata | duration_ms=0.00 | status=SKIPPED | reason=cache_hit"
                )
                logger.info(
                    "Performance | stage=retrieval_deduplication | duration_ms=0.00 | status=SKIPPED | reason=cache_hit"
                )
                logger.info(
                    "Performance | stage=retrieval_context | duration_ms=0.00 | status=SKIPPED | reason=cache_hit"
                )
                logger.info(
                    "Performance | stage=retrieval_cache_store | duration_ms=0.00 | status=SKIPPED | reason=cache_hit"
                )

                duration_ms = (time.perf_counter() - retrieval_start) * 1000
                logger.info(
                    "Performance | stage=retrieval_total | duration_ms=%.2f | status=SUCCESS | cache=HIT | key=%s | candidates=%d",
                    duration_ms,
                    cache_key[:12],
                    len(cached_result["products"]),
                )

                return {
                    "query": user_query,
                    "search_results": cached_result["search_results"],
                    "products": cached_result["products"],
                    "context": cached_result["context"],
                    "cache": {
                        "status": "HIT",
                        "result_count": len(cached_result["products"])
                    }
                }

            # Step 2: Query embedding.
            embed_start = time.perf_counter()
            query_embedding = self.query_processor.process_query(
                semantic_query
            )
            embed_ms = (time.perf_counter() - embed_start) * 1000
            logger.info(
                "Performance | stage=retrieval_embedding | duration_ms=%.2f | status=SUCCESS",
                embed_ms,
            )

            # Step 3: FAISS search.
            faiss_start = time.perf_counter()
            search_results = self.semantic_searcher.search(
                query_embedding,
                top_k=candidate_k,
                allowed_vector_ids=allowed_vector_ids
            )

            search_results = sorted(
                search_results,
                key=lambda result: result.get(
                    "similarity_score", 0.0
                ),
                reverse=True
            )
            faiss_ms = (time.perf_counter() - faiss_start) * 1000
            logger.info(
                "Performance | stage=retrieval_faiss_search | duration_ms=%.2f | status=SUCCESS | raw_matches=%d | scoped_vectors=%s",
                faiss_ms,
                len(search_results),
                scoped_count_label,
            )

            # Step 4: Metadata retrieval.
            metadata_start = time.perf_counter()
            vector_ids = [
                result["vector_id"]
                for result in search_results
            ]

            products = self.metadata_retriever.retrieve_metadata(
                vector_ids
            )
            metadata_ms = (time.perf_counter() - metadata_start) * 1000
            logger.info(
                "Performance | stage=retrieval_metadata | duration_ms=%.2f | status=SUCCESS | records=%d",
                metadata_ms,
                len(products),
            )

            # Step 5: Deduplicate product chunks.
            dedup_start = time.perf_counter()
            unique_products = {}

            for product, result in zip(products, search_results):

                metadata = product.get("metadata", {})
                product_id = metadata.get("product_id")

                if not product_id:
                    continue

                if (
                    product_id not in unique_products
                    or result["similarity_score"]
                    > unique_products[product_id]["similarity_score"]
                ):
                    unique_products[product_id] = {
                        "product": product,
                        "similarity_score": result["similarity_score"],
                        "search_result": result
                    }

            ranked_products = sorted(
                unique_products.values(),
                key=lambda item: item["similarity_score"],
                reverse=True
            )[:candidate_k]

            products = [
                item["product"]
                for item in ranked_products
            ]

            search_results = [
                item["search_result"]
                for item in ranked_products
            ]
            dedup_ms = (time.perf_counter() - dedup_start) * 1000
            logger.info(
                "Performance | stage=retrieval_deduplication | duration_ms=%.2f | status=SUCCESS | unique_candidates=%d",
                dedup_ms,
                len(products),
            )

            # Step 6: Context preparation.
            context_start = time.perf_counter()
            context = self.context_builder.build_context(
                products,
                search_results
            )
            context_ms = (time.perf_counter() - context_start) * 1000
            logger.info(
                "Performance | stage=retrieval_context | duration_ms=%.2f | status=SUCCESS | context_chars=%d",
                context_ms,
                len(context),
            )

            result = {
                "query": user_query,
                "search_results": search_results,
                "products": products,
                "context": context,
                "cache": {
                    "status": "MISS",
                    "result_count": len(products)
                }
            }

            # Step 7: Store a defensive copy.
            cache_store_start = time.perf_counter()
            self.retrieval_cache.set(
                cache_key,
                {
                    "search_results": search_results,
                    "products": products,
                    "context": context
                },
                alias_key=alias_key,
            )
            cache_store_ms = (time.perf_counter() - cache_store_start) * 1000
            logger.info(
                "Performance | stage=retrieval_cache_store | duration_ms=%.2f | status=SUCCESS | key=%s",
                cache_store_ms,
                cache_key[:12],
            )

            duration_ms = (time.perf_counter() - retrieval_start) * 1000
            logger.info(
                "Performance | stage=retrieval_total | duration_ms=%.2f | status=SUCCESS | cache=MISS | key=%s | raw_matches=%d | candidates=%d",
                duration_ms,
                cache_key[:12],
                len(search_results),
                len(products),
            )

            return deepcopy(result)

        except Exception as error:
            duration_ms = (time.perf_counter() - retrieval_start) * 1000
            logger.error(
                "Performance | stage=retrieval_total | duration_ms=%.2f | status=ERROR | error=%s | key=%s | category_scope=%s",
                duration_ms,
                type(error).__name__,
                cache_key[:12],
                category_scope or "ALL",
            )
            raise

    @staticmethod
    def _get_structured_filters(filters):
        structured_filter_keys = [
            "min_rating",
            "max_rating",
            "min_rating_inclusive",
            "max_rating_inclusive",
            "min_price",
            "max_price",
            "min_price_inclusive",
            "max_price_inclusive",
        ]
        return {
            key: filters[key]
            for key in structured_filter_keys
            if key in filters
            and (
                key.endswith("_inclusive")
                or filters[key] is not None
            )
        }

    def _reuse_previous_products(
        self, previous_products, filters, candidate_limit
    ):
        existing_scores = {}
        product_ids = []

        for product in previous_products:
            metadata = product.get("metadata") or {}
            parent_asin = (
                metadata.get("parent_asin")
                or product.get("parent_asin")
            )
            if not parent_asin:
                continue

            pid = str(parent_asin)
            if pid not in existing_scores:
                product_ids.append(pid)
                existing_scores[pid] = self._safe_float(
                    product.get("semantic_score"),
                    0.0,
                )

        structured_filters = self._get_structured_filters(filters)

        if not structured_filters:
            reused = [dict(product) for product in previous_products]
            for product in reused:
                metadata = product.get("metadata") or {}
                pid = str(
                    metadata.get("parent_asin")
                    or product.get("parent_asin")
                    or ""
                )
                if pid in existing_scores:
                    product["semantic_score"] = existing_scores[pid]
            return reused, None

        if not product_ids:
            return [], {"products": [], "total_matches": 0}

        filter_limit = max(candidate_limit, len(product_ids))
        structured_data = self.structured_retriever.filter_products(
            **structured_filters,
            product_ids=product_ids,
            limit=filter_limit,
        )
        products = list(structured_data.get("products", []))

        previous_order = {
            pid: position for position, pid in enumerate(product_ids)
        }
        products.sort(
            key=lambda product: previous_order.get(
                str(product.get("parent_asin", "")),
                len(previous_order),
            )
        )
        for product in products:
            pid = str(product.get("parent_asin", ""))
            product["semantic_score"] = existing_scores.get(pid, 0.0)

        return products, structured_data

    def _retrieve_scoped_candidates(
        self,
        rewritten_query,
        semantic_description,
        filters,
        top_k,
        user_query=None,
        intent_type=None,
        ranking_preference="RECOMMENDED",
        uses_previous_products=False,
    ):
        index_total = getattr(
            getattr(self.semantic_searcher, "index", None),
            "ntotal",
            max(top_k * 20, 100),
        )
        candidate_limit = min(max(top_k * 20, 100), index_total)

        category_start = time.perf_counter()
        category_candidates = self.category_searcher.search(
            semantic_description,
            top_k=60,
        )

        raw_selected = self.category_selector.select_categories(
            rewritten_query,
            category_candidates,
        )
        category_selection_failed = raw_selected is None
        selected_categories = raw_selected or []

        allowed_vector_ids = None
        category_scope = None

        if selected_categories:
            scoped_ids = (
                self.metadata_retriever.get_vector_ids_for_categories(
                    selected_categories
                )
            )
            if len(scoped_ids) >= max(top_k * 4, 20):
                allowed_vector_ids = scoped_ids
                category_scope = "|".join(sorted(selected_categories))
                execution_branch = "CATEGORY_SCOPED_SEMANTIC_SEARCH"
                logger.info(
                    "Category-scoped search | vectors=%d | categories=%d",
                    len(allowed_vector_ids),
                    len(selected_categories),
                )
            else:
                execution_branch = "GLOBAL_SEMANTIC_SEARCH"
                logger.info(
                    "Selected category pool too small (%d); using global semantic search.",
                    len(scoped_ids),
                )
        else:
            execution_branch = "GLOBAL_SEMANTIC_SEARCH"
            if category_selection_failed:
                logger.warning(
                    "Category selection failed; falling back to global semantic search."
                )

        category_ms = (time.perf_counter() - category_start) * 1000
        cat_log = logger.warning if category_selection_failed else logger.info
        cat_log(
            "Performance | stage=category_selection | duration_ms=%.2f | status=%s | candidates=%d | selected=%d",
            category_ms,
            "FAILURE" if category_selection_failed else "SUCCESS",
            len(category_candidates),
            len(selected_categories),
        )

        retrieve_top_k = (
            max(top_k * 8, 40)
            if allowed_vector_ids is not None
            else max(top_k * 20, 100)
        )

        repeat_context = None
        if user_query and intent_type and not uses_previous_products:
            repeat_context = {
                "user_query": user_query,
                "intent_type": intent_type,
                "filters": filters,
                "ranking_preference": ranking_preference,
                "uses_previous_products": False,
            }

        semantic_kwargs = {
            "user_query": rewritten_query,
            "top_k": retrieve_top_k,
            "semantic_description": semantic_description,
            "allowed_vector_ids": allowed_vector_ids,
            "category_scope": category_scope,
        }
        if repeat_context is not None:
            semantic_kwargs["repeat_context"] = repeat_context

        retrieval_stage_start = time.perf_counter()
        semantic_result = self.retrieve(**semantic_kwargs)
        cache_info = semantic_result.get("cache")
        search_results = semantic_result.get("search_results", [])

        semantic_scores = {}
        product_ids = []

        for product, result in zip(
            semantic_result.get("products", []),
            search_results,
        ):
            metadata = product.get("metadata") or {}
            parent_asin = (
                metadata.get("parent_asin")
                or product.get("parent_asin")
            )
            if not parent_asin:
                continue

            product_id = str(parent_asin)
            if product_id not in semantic_scores:
                product_ids.append(product_id)

            score = float(result.get("similarity_score", 0.0))
            semantic_scores[product_id] = max(
                semantic_scores.get(product_id, float("-inf")),
                score,
            )

        print("\nUnique semantic candidate products:", len(product_ids))

        if not product_ids:
            retrieval_stage_ms = (time.perf_counter() - retrieval_stage_start) * 1000
            logger.info(
                "Performance | stage=semantic_retrieval | duration_ms=%.2f | status=SUCCESS | intent=%s | branch=%s | cache=%s | candidates=0",
                retrieval_stage_ms,
                intent_type or "UNSPECIFIED",
                execution_branch,
                (cache_info or {}).get("status", "NONE"),
            )
            return (
                [],
                {"products": [], "total_matches": 0},
                search_results,
                execution_branch,
                category_candidates,
                selected_categories,
                category_selection_failed,
                cache_info,
            )

        structured_filters = self._get_structured_filters(filters)
        print("\nApplying Explicit Structured Constraints:")
        print(structured_filters)

        filter_limit = max(candidate_limit, len(product_ids))
        structured_data = self.structured_retriever.filter_products(
            **structured_filters,
            product_ids=product_ids,
            limit=filter_limit,
        )

        products = list(structured_data.get("products", []))

        for product in products:
            product_id = str(product.get("parent_asin", ""))
            product["semantic_score"] = semantic_scores.get(product_id, 0.0)

        semantic_order = {
            product_id: position
            for position, product_id in enumerate(product_ids)
        }
        products.sort(
            key=lambda product: semantic_order.get(
                str(product.get("parent_asin", "")),
                len(semantic_order),
            )
        )

        retrieval_stage_ms = (time.perf_counter() - retrieval_stage_start) * 1000
        logger.info(
            "Performance | stage=semantic_retrieval | duration_ms=%.2f | status=SUCCESS | intent=%s | branch=%s | cache=%s | candidates=%d",
            retrieval_stage_ms,
            intent_type or "UNSPECIFIED",
            execution_branch,
            (cache_info or {}).get("status", "NONE"),
            len(products),
        )

        return (
            products,
            structured_data,
            search_results,
            execution_branch,
            category_candidates,
            selected_categories,
            category_selection_failed,
            cache_info,
        )

    def _rank_and_select_products(self, products, ranking_preference, limit):
        if not products:
            return []

        original_products = list(products)
        product_count = len(original_products)

        def get_number(value, default=None):
            try:
                if value is None:
                    return default
                number = float(value)
                if number != number:
                    return default
                return number
            except (TypeError, ValueError):
                return default

        def get_price(value):
            try:
                if value is None:
                    return None
                cleaned = (
                    str(value)
                    .strip()
                    .replace(",", "")
                    .replace("$", "")
                    .replace("₹", "")
                    .replace("€", "")
                    .replace("£", "")
                )
                price = float(cleaned)
                if price != price or price < 0:
                    return None
                return price
            except (TypeError, ValueError):
                return None

        semantic_values = [
            get_number(product.get("semantic_score"), 0.0)
            for product in original_products
        ]
        semantic_order = sorted(
            range(product_count),
            key=lambda i: semantic_values[i],
            reverse=True,
        )
        semantic_ranks = {
            index: rank for rank, index in enumerate(semantic_order)
        }

        popularity_values = [
            get_number(product.get("rating_number"), 0.0)
            for product in original_products
        ]
        popularity_order = sorted(
            range(product_count),
            key=lambda i: popularity_values[i],
            reverse=True,
        )
        popularity_ranks = {
            index: rank for rank, index in enumerate(popularity_order)
        }

        scored_products = []
        for index, product in enumerate(original_products):
            if product_count > 1:
                semantic_score = (
                    product_count - 1 - semantic_ranks[index]
                ) / (product_count - 1)
                popularity_score = (
                    product_count - 1 - popularity_ranks[index]
                ) / (product_count - 1)
            else:
                semantic_score = 1.0
                popularity_score = 1.0

            rating = get_number(product.get("average_rating"))
            if rating is not None:
                rating_score = max(0.0, min(rating, 5.0)) / 5.0
            else:
                rating_score = 0.5

            recommendation_score = (
                0.45 * semantic_score
                + 0.35 * rating_score
                + 0.20 * popularity_score
            )
            scored_products.append((recommendation_score, index, product))

        print(f"\nApplying Ranking Mode: {ranking_preference}")

        if ranking_preference == "HIGHEST_RATED":
            scored_products.sort(
                key=lambda item: (
                    get_number(item[2].get("average_rating")) is None,
                    -(get_number(item[2].get("average_rating")) or 0.0),
                    item[1],
                )
            )
        elif ranking_preference == "MOST_POPULAR":
            scored_products.sort(
                key=lambda item: (
                    get_number(item[2].get("rating_number")) is None,
                    -(get_number(item[2].get("rating_number")) or 0.0),
                    item[1],
                )
            )
        elif ranking_preference == "LOWEST_PRICE":
            scored_products.sort(
                key=lambda item: (
                    parse_price_value(item[2].get("price")) is None,
                    parse_price_value(item[2].get("price")) or 0.0,
                    item[1],
                )
            )
        else:
            scored_products.sort(key=lambda item: (-item[0], item[1]))

        return [item[2] for item in scored_products[:limit]]

    @staticmethod
    def _filter_products_for_answerability(
        intent_type, products, answerability_result
    ):
        if answerability_result.get("status") is None:
            print(
                "[ANSWERABILITY_EXTRACTION_ERROR] Attribute or requirement "
                "extraction failed. Failing closed."
            )
            return []

        if intent_type in {"PRODUCT_COMPARISON", "PRODUCT_DETAILS"}:
            coverage = answerability_result.get("product_coverage") or []
            if not coverage:
                return products

            conditioned = [
                attr
                for attr in (
                    answerability_result.get("conditioned_attributes") or []
                )
                if attr
            ]
            kept_indices = set()
            for item in coverage:
                idx = item.get("product_index")
                if not isinstance(idx, int) or not (0 <= idx < len(products)):
                    continue
                condition_results = item.get("condition_results") or {}
                if "NOT_SATISFIED" in condition_results.values():
                    continue
                if conditioned and any(
                    condition_results.get(attr) != "SATISFIED"
                    for attr in conditioned
                ):
                    continue
                kept_indices.add(idx)

            return [
                product
                for index, product in enumerate(products)
                if index in kept_indices
            ]

        matching_indices = answerability_result.get(
            "matching_product_indices"
        )
        if matching_indices is None:
            print("Matching product indices unavailable. Failing closed.")
            return []

        valid_indices = {
            index
            for index in matching_indices
            if isinstance(index, int) and 0 <= index < len(products)
        }
        return [
            product
            for index, product in enumerate(products)
            if index in valid_indices
        ]

    def chat(self, user_query, top_k=5, memory=None):

        chat_start = time.perf_counter()
        session_memory = (
            memory if memory is not None else self.memory
        )
        cache_info = None

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("User query cannot be empty.")

        # Step 5: Retrieve conversation history.
        history_start = time.perf_counter()
        conversation_history = (
            session_memory.get_formatted_history()
        )
        history_ms = (time.perf_counter() - history_start) * 1000
        logger.info(
            "Performance | stage=conversation_history | duration_ms=%.2f | status=SUCCESS | chars=%d",
            history_ms,
            len(conversation_history),
        )

        # Step 6: Analyze the latest query.
        query_start = time.perf_counter()
        query_analysis = self.query_rewriter.analyze_query(
            user_query=user_query,
            conversation_history=conversation_history
        )
        query_ms = (time.perf_counter() - query_start) * 1000

        scope_status = query_analysis.get(
            "scope_status",
            "ERROR"
        )
        clarification_needed = bool(
            query_analysis.get("clarification_needed", False)
        )
        clarification_message = query_analysis.get(
            "clarification_message"
        )
        preferences = query_analysis.get("preferences") or []
        if not isinstance(preferences, list):
            preferences = []

        query_is_error = (
            scope_status == "ERROR"
            or scope_status not in {"IN_SCOPE", "OUT_OF_SCOPE", "AMBIGUOUS"}
        )
        qu_log = logger.warning if query_is_error else logger.info
        qu_log(
            "Performance | stage=query_understanding | duration_ms=%.2f | status=%s | intent=%s | scope=%s",
            query_ms,
            "ERROR" if query_is_error else "SUCCESS",
            query_analysis.get("intent_type"),
            scope_status,
        )

        if query_is_error:
            logger.warning(
                "Query failed | stage=query_understanding | scope_status=%s",
                scope_status,
            )

            answer = (
                "I couldn't process your request right now due to a "
                "temporary query analysis error. Please try again."
            )

        elif scope_status == "OUT_OF_SCOPE":

            answer = (
                "I'm SAGO, a product intelligence chatbot. "
                "I can help you search, explore, filter, and compare "
                "products available in my dataset. "
                "Please ask me a product-related question."
            )

        elif scope_status == "AMBIGUOUS" or clarification_needed:

            answer = (
                clarification_message
                if isinstance(clarification_message, str)
                and clarification_message.strip()
                else (
                    "I'm not sure I understood your request. "
                    "Could you clarify what product or product-related "
                    "information you are looking for?"
                )
            )

        else:
            answer = None

        if answer is not None:
            for skipped_stage in (
                "category_selection",
                "semantic_retrieval",
                "relevance_validation",
                "answerability_validation",
                "ranking_and_context",
                "response_generation",
                "memory_update",
            ):
                logger.info(
                    "Performance | stage=%s | duration_ms=0.00 | status=SKIPPED | reason=%s",
                    skipped_stage,
                    scope_status.lower(),
                )

            early_total_ms = (time.perf_counter() - chat_start) * 1000
            early_log = logger.warning if query_is_error else logger.info
            early_log(
                "Performance | stage=chat_total | duration_ms=%.2f | status=%s | intent=%s | branch=EARLY_RETURN | cache=NONE | scope=%s",
                early_total_ms,
                "ERROR" if query_is_error else "EARLY_RETURN",
                query_analysis.get("intent_type"),
                scope_status,
            )

            return {
                "original_query": user_query,
                "rewritten_query": query_analysis.get(
                    "search_query", user_query
                ),
                "intent": query_analysis.get("intent"),
                "intent_type": query_analysis.get("intent_type"),
                "scope_status": scope_status,
                "clarification_needed": clarification_needed,
                "clarification_message": clarification_message,
                "preferences": preferences,
                "search_results": [],
                "products": [],
                "structured_data": None,
                "context": "",
                "answer": answer,
                "conversation_history": conversation_history,
                "answerability": None
            }

        intent = query_analysis.get("intent", "PRODUCT_SEARCH")

        intent_type = query_analysis.get(
            "intent_type",
            "PRODUCT_SEARCH"
        )

        rewritten_query = query_analysis.get(
            "search_query",
            user_query
        )
        semantic_description = (
            query_analysis.get("semantic_description")
            or rewritten_query
        )
        ranking_preference = query_analysis.get(
            "ranking_preference",
            "RECOMMENDED"
        )
        uses_previous_products = bool(
            query_analysis.get("uses_previous_products", False)
        )
        filters = dict(query_analysis.get("filters", {}) or {})

        print("\nOriginal Query:")
        print(user_query)

        print("\nDetected Intent:")
        print(intent)

        print("\nDetailed Intent:")
        print(intent_type)

        print("\nRewritten Query:")
        print(rewritten_query)

        print("\nDetected Ranking Preference:")
        print(ranking_preference)

        # Step 7: Select retrieval strategy.
        search_results = []
        products = []
        structured_data = None
        context = ""
        answerability_result = None
        execution_branch = "UNSET"
        category_candidates = []
        selected_categories = []
        category_filtered_count = 0
        category_selection_failed = False
        relevance_validation_failed = False
        missing_previous_context = False
        fresh_retrieval = False

        previous_products = session_memory.get_latest_products()
        if not previous_products:
            previous_products = session_memory.get_candidate_products()

        index_total = getattr(
            getattr(self.semantic_searcher, "index", None),
            "ntotal",
            max(top_k * 20, 100),
        )
        candidate_limit = min(max(top_k * 20, 100), index_total)

        if intent_type == "CONFIRMATION":

            execution_branch = "CONFIRMATION"
            print("\nStep 7: Handling Confirmation Without Retrieval")
            logger.info(
                "Performance | stage=category_selection | duration_ms=0.00 | status=SKIPPED | intent=%s",
                intent_type,
            )

            reuse_start = time.perf_counter()
            if previous_products:
                products, structured_data = self._reuse_previous_products(
                    previous_products=previous_products,
                    filters={},
                    candidate_limit=candidate_limit,
                )
                context = self._build_product_context(products)
            else:
                products = []
                context = (
                    "The user sent a brief conversational confirmation or "
                    "acknowledgment with no active product list. "
                    "Respond briefly and offer further assistance."
                )
            reuse_ms = (time.perf_counter() - reuse_start) * 1000
            logger.info(
                "Performance | stage=semantic_retrieval | duration_ms=%.2f | status=SKIPPED | intent=%s | branch=%s | cache=NONE | candidates=%d",
                reuse_ms,
                intent_type,
                execution_branch,
                len(products),
            )

        elif intent_type == "CATEGORY_LIST":

            execution_branch = "CATEGORY_LIST"
            print("\nStep 7: Intelligent Category Listing")

            cat_start = time.perf_counter()
            category_candidates = self.category_searcher.search(
                semantic_description,
                top_k=50,
            )

            raw_selected = self.category_selector.select_categories(
                rewritten_query,
                category_candidates,
            )
            category_selection_failed = raw_selected is None
            selected_categories = raw_selected or []
            cat_ms = (time.perf_counter() - cat_start) * 1000
            cat_log = logger.warning if category_selection_failed else logger.info
            cat_log(
                "Performance | stage=category_selection | duration_ms=%.2f | status=%s | candidates=%d | selected=%d",
                cat_ms,
                "FAILURE" if category_selection_failed else "SUCCESS",
                len(category_candidates),
                len(selected_categories),
            )
            logger.info(
                "Performance | stage=semantic_retrieval | duration_ms=0.00 | status=SKIPPED | intent=%s | branch=%s | cache=NONE",
                intent_type,
                execution_branch,
            )

            if selected_categories:
                candidate_counts = {
                    item["category_path"]: item["product_count"]
                    for item in category_candidates
                }

                context = (
                    "AVAILABLE PRODUCT CATEGORY PATHS:\n\n"
                    "The following are the exact category paths selected "
                    "from the product catalogue:\n\n"
                )
                for index, category in enumerate(selected_categories, start=1):
                    context += (
                        f"{index}. {category}\n"
                        f"Products in category: "
                        f"{candidate_counts.get(category, 'Unknown')}\n\n"
                    )
                context += (
                    f"Total selected category paths: "
                    f"{len(selected_categories)}\n"
                    "Report these detailed category paths to the user. "
                    "Do not replace them with broad main_category labels."
                )
            else:
                context = (
                    "No sufficiently relevant product categories "
                    "were identified for this catalogue request."
                )

            products = []

        elif intent_type == "CATALOG_REQUEST":

            execution_branch = "CATALOGUE_INTELLIGENCE"
            print("\nStep 7: Intelligent Product Catalogue Retrieval")

            cat_start = time.perf_counter()
            category_candidates = self.category_searcher.search(
                semantic_description,
                top_k=50,
            )

            raw_selected = self.category_selector.select_categories(
                rewritten_query,
                category_candidates,
            )
            category_selection_failed = raw_selected is None
            selected_categories = raw_selected or []
            allowed_vector_ids = []
            if selected_categories:
                allowed_vector_ids = (
                    self.metadata_retriever.get_vector_ids_for_categories(
                        selected_categories
                    )
                )
            cat_ms = (time.perf_counter() - cat_start) * 1000
            cat_log = logger.warning if category_selection_failed else logger.info
            cat_log(
                "Performance | stage=category_selection | duration_ms=%.2f | status=%s | candidates=%d | selected=%d",
                cat_ms,
                "FAILURE" if category_selection_failed else "SUCCESS",
                len(category_candidates),
                len(selected_categories),
            )

            if selected_categories and allowed_vector_ids:
                catalog_ret_start = time.perf_counter()
                catalog_limit = min(
                    max(top_k * 8, 40),
                    len(allowed_vector_ids),
                )

                catalog_repeat_context = (
                    {
                        "user_query": user_query,
                        "intent_type": intent_type,
                        "filters": filters,
                        "ranking_preference": ranking_preference,
                        "uses_previous_products": False,
                    }
                    if not uses_previous_products
                    else None
                )
                catalog_retrieve_kwargs = {
                    "user_query": rewritten_query,
                    "top_k": catalog_limit,
                    "semantic_description": semantic_description,
                    "allowed_vector_ids": allowed_vector_ids,
                    "category_scope": "|".join(sorted(selected_categories)),
                }
                if catalog_repeat_context is not None:
                    catalog_retrieve_kwargs["repeat_context"] = (
                        catalog_repeat_context
                    )

                semantic_result = self.retrieve(**catalog_retrieve_kwargs)
                cache_info = semantic_result.get("cache")
                search_results = semantic_result.get("search_results", [])
                semantic_products = semantic_result.get("products", [])

                product_ids = []
                semantic_scores = {}

                for product, result in zip(semantic_products, search_results):
                    metadata = product.get("metadata") or {}
                    parent_asin = (
                        metadata.get("parent_asin")
                        or product.get("parent_asin")
                    )
                    if not parent_asin:
                        continue

                    product_id = str(parent_asin)
                    if product_id not in semantic_scores:
                        product_ids.append(product_id)

                    semantic_scores[product_id] = max(
                        semantic_scores.get(product_id, float("-inf")),
                        float(result.get("similarity_score", 0.0)),
                    )

                if product_ids:
                    structured_filters = self._get_structured_filters(filters)
                    structured_data = (
                        self.structured_retriever.filter_products(
                            **structured_filters,
                            product_ids=product_ids,
                            category_paths=selected_categories,
                            limit=len(product_ids),
                        )
                    )
                    products = list(structured_data.get("products", []))
                    category_filtered_count = structured_data.get(
                        "total_matches", len(products)
                    )

                    semantic_order = {
                        pid: pos for pos, pid in enumerate(product_ids)
                    }
                    products.sort(
                        key=lambda product: semantic_order.get(
                            str(product.get("parent_asin", "")),
                            len(semantic_order),
                        )
                    )
                    for product in products:
                        pid = str(product.get("parent_asin", ""))
                        product["semantic_score"] = semantic_scores.get(pid, 0.0)
                    fresh_retrieval = True

                catalog_ret_ms = (time.perf_counter() - catalog_ret_start) * 1000
                logger.info(
                    "Performance | stage=semantic_retrieval | duration_ms=%.2f | status=SUCCESS | intent=%s | branch=%s | cache=%s | candidates=%d",
                    catalog_ret_ms,
                    intent_type,
                    execution_branch,
                    (cache_info or {}).get("status", "NONE"),
                    len(products),
                )
            else:
                logger.info(
                    "Performance | stage=semantic_retrieval | duration_ms=0.00 | status=SKIPPED | intent=%s | branch=%s | cache=NONE",
                    intent_type,
                    execution_branch,
                )

        elif intent_type in {"PRODUCT_COMPARISON", "PRODUCT_DETAILS"}:

            if uses_previous_products:
                execution_branch = f"PREVIOUS_{intent_type}"
                logger.info(
                    "Performance | stage=category_selection | duration_ms=0.00 | status=SKIPPED | intent=%s",
                    intent_type,
                )
                reuse_start = time.perf_counter()
                if previous_products:
                    print(f"\nStep 7: Reusing Products for {intent_type}")
                    products, structured_data = self._reuse_previous_products(
                        previous_products=previous_products,
                        filters=filters,
                        candidate_limit=candidate_limit,
                    )
                else:
                    print(
                        f"\nNo previous products available for {intent_type}."
                    )
                    missing_previous_context = True
                    products = []
                reuse_ms = (time.perf_counter() - reuse_start) * 1000
                logger.info(
                    "Performance | stage=semantic_retrieval | duration_ms=%.2f | status=SKIPPED | intent=%s | branch=%s | cache=NONE | candidates=%d",
                    reuse_ms,
                    intent_type,
                    execution_branch,
                    len(products),
                )
            else:
                (
                    products,
                    structured_data,
                    search_results,
                    execution_branch,
                    category_candidates,
                    selected_categories,
                    category_selection_failed,
                    cache_info,
                ) = self._retrieve_scoped_candidates(
                    rewritten_query=rewritten_query,
                    semantic_description=semantic_description,
                    filters=filters,
                    top_k=top_k,
                    user_query=user_query,
                    intent_type=intent_type,
                    ranking_preference=ranking_preference,
                    uses_previous_products=uses_previous_products,
                )
                fresh_retrieval = True

        elif intent_type in {"PRODUCT_SEARCH", "FILTER_SEARCH", "FOLLOW_UP"}:

            if uses_previous_products:
                execution_branch = "PREVIOUS_PRODUCT_REFINEMENT"
                logger.info(
                    "Performance | stage=category_selection | duration_ms=0.00 | status=SKIPPED | intent=%s",
                    intent_type,
                )
                reuse_start = time.perf_counter()
                if previous_products:
                    products, structured_data = self._reuse_previous_products(
                        previous_products=previous_products,
                        filters=filters,
                        candidate_limit=candidate_limit,
                    )
                else:
                    missing_previous_context = True
                    products = []
                reuse_ms = (time.perf_counter() - reuse_start) * 1000
                logger.info(
                    "Performance | stage=semantic_retrieval | duration_ms=%.2f | status=SKIPPED | intent=%s | branch=%s | cache=NONE | candidates=%d",
                    reuse_ms,
                    intent_type,
                    execution_branch,
                    len(products),
                )
            else:
                (
                    products,
                    structured_data,
                    search_results,
                    execution_branch,
                    category_candidates,
                    selected_categories,
                    category_selection_failed,
                    cache_info,
                ) = self._retrieve_scoped_candidates(
                    rewritten_query=rewritten_query,
                    semantic_description=semantic_description,
                    filters=filters,
                    top_k=top_k,
                    user_query=user_query,
                    intent_type=intent_type,
                    ranking_preference=ranking_preference,
                    uses_previous_products=uses_previous_products,
                )
                fresh_retrieval = True

        else:

            logger.warning(
                "Unsupported intent_type=%s; defaulting to scoped semantic search.",
                intent_type,
            )
            (
                products,
                structured_data,
                search_results,
                execution_branch,
                category_candidates,
                selected_categories,
                category_selection_failed,
                cache_info,
            ) = self._retrieve_scoped_candidates(
                rewritten_query=rewritten_query,
                semantic_description=semantic_description,
                filters=filters,
                top_k=top_k,
                user_query=user_query,
                intent_type=intent_type,
                ranking_preference=ranking_preference,
                uses_previous_products=uses_previous_products,
            )
            fresh_retrieval = True

        # Step 7.5.1: Product Relevance Validation (only for fresh retrievals;
        # reused follow-up/details/comparison products were already validated).
        if products and fresh_retrieval:
            rel_start = time.perf_counter()

            relevance_result = (
                self.answerability_validator.validate_product_relevance(
                    user_query=user_query,
                    products=products,
                    preferences=preferences,
                )
            )

            relevance_status = relevance_result.get("status")

            if relevance_status in {"SUCCESS", "PARTIAL_SUCCESS"}:
                relevant_indices = set(
                    relevance_result.get("relevant_product_indices", [])
                )
                products = [
                    product
                    for index, product in enumerate(products)
                    if index in relevant_indices
                ]

                if relevance_status == "PARTIAL_SUCCESS":
                    logger.warning(
                        "[RELEVANCE_PARTIAL_SUCCESS] Retained relevant products; failed_batches=%s/%s",
                        relevance_result.get("failed_batches"),
                        relevance_result.get("total_batches"),
                    )
            else:
                logger.error(
                    "[RELEVANCE_VALIDATION_ERROR] Product relevance validation failed across all batches. Failing closed."
                )
                relevance_validation_failed = True
                products = []

            rel_ms = (time.perf_counter() - rel_start) * 1000
            rel_log = (
                logger.error
                if relevance_validation_failed
                else (logger.warning if relevance_status == "PARTIAL_SUCCESS" else logger.info)
            )
            rel_log(
                "Performance | stage=relevance_validation | duration_ms=%.2f | status=%s | remaining_candidates=%d",
                rel_ms,
                relevance_status or "ERROR",
                len(products),
            )
        else:
            logger.info(
                "Performance | stage=relevance_validation | duration_ms=0.00 | status=SKIPPED | intent=%s",
                intent_type,
            )

        # Step 7.5: Answerability Validation
        if products and intent_type not in {
            "CATEGORY_LIST",
            "CATALOG_REQUEST",
            "CONFIRMATION",
        }:
            ans_start = time.perf_counter()

            answerability_result = (
                self.answerability_validator.validate_answerability(
                    user_query=user_query,
                    products=products,
                    ranking_preference=ranking_preference,
                )
            )

            products = self._filter_products_for_answerability(
                intent_type=intent_type,
                products=products,
                answerability_result=answerability_result,
            )
            ans_ms = (time.perf_counter() - ans_start) * 1000
            ans_status = answerability_result.get("status")
            ans_log = logger.error if ans_status is None else logger.info
            ans_log(
                "Performance | stage=answerability_validation | duration_ms=%.2f | status=%s | remaining_candidates=%d",
                ans_ms,
                ans_status or "ERROR",
                len(products),
            )
        else:
            logger.info(
                "Performance | stage=answerability_validation | duration_ms=0.00 | status=SKIPPED | intent=%s",
                intent_type,
            )

        # Step 7.6: Final Product Ranking and Context Preparation
        ranking_context_start = time.perf_counter()
        total_matches = (
            structured_data.get("total_matches", len(products))
            if structured_data is not None
            else len(products)
        )
        validated_count = len(products)

        if intent_type == "CATALOG_REQUEST":
            display_limit = min(len(products), max(top_k * 4, 20))
            if products:
                products = self._rank_and_select_products(
                    products=products,
                    ranking_preference=ranking_preference,
                    limit=display_limit,
                )
                session_memory.set_candidate_products(products)

            if structured_data is not None:
                structured_data["products"] = products
                structured_data["returned_count"] = len(products)
                structured_data["validated_count"] = validated_count

            if products:
                context = (
                    "Semantically retrieved and category-validated "
                    "product catalogue\n"
                    f"Matching retrieved products: {validated_count}\n"
                    f"Showing {len(products)} products:\n\n"
                    + self._build_product_context(products)
                )
            else:
                context = (
                    "No matching products were found in the selected "
                    "catalogue categories."
                )

        elif intent_type in {
            "PRODUCT_SEARCH",
            "FILTER_SEARCH",
            "FOLLOW_UP",
        } or (
            fresh_retrieval
            and intent_type in {"PRODUCT_DETAILS", "PRODUCT_COMPARISON"}
        ):
            print("\nStep 7.6: Final Product Selection")

            if products:
                products = self._rank_and_select_products(
                    products=products,
                    ranking_preference=ranking_preference,
                    limit=top_k,
                )
                if not uses_previous_products or intent_type == "FOLLOW_UP":
                    session_memory.set_candidate_products(products)
                    print(
                        "\nCandidate pool updated:",
                        len(session_memory.get_candidate_products()),
                    )

            if structured_data is not None:
                structured_data["products"] = products
                structured_data["returned_count"] = len(products)
                structured_data["validated_count"] = validated_count

            if intent_type == "FILTER_SEARCH":
                context = self._build_filter_context(
                    products=products,
                    total_matches=total_matches,
                    validated_count=validated_count,
                )
            elif intent_type != "CATEGORY_LIST":
                context = self._build_product_context(products)

        elif intent_type not in {"CATEGORY_LIST", "CONFIRMATION"}:
            context = self._build_product_context(products)

        if preferences and products:
            context += (
                "\n\nUSER PREFERENCES (soft preferences, not mandatory filters):\n"
                + ", ".join(str(pref) for pref in preferences)
                + "\n"
            )

        # Add answerability information after final context construction.
        if (
            answerability_result
            and answerability_result.get("status")
        ):

            context += (
                "\n\nANSWERABILITY VALIDATION RESULTS:\n"
                f"Status: {answerability_result.get('status')}\n"
                f"Reason: {answerability_result.get('reason')}\n"
            )

            if answerability_result.get("available_attributes"):

                context += (
                    "Available Attributes: "
                    f"{answerability_result['available_attributes']}\n"
                )

            if answerability_result.get("missing_attributes"):

                context += (
                    "Missing Attributes: "
                    f"{answerability_result['missing_attributes']}\n"
                )

            if answerability_result.get("extraction_failed_attributes"):

                context += (
                    "Unverified Attributes (extraction failed, not confirmed missing): "
                    f"{answerability_result['extraction_failed_attributes']}\n"
                )

            context += (
                "\nUse these validation results when answering. "
                "Do not invent missing product specifications. "
                "Clearly explain when requested information "
                "is unavailable, and distinguish unverified specifications "
                "caused by extraction errors from confirmed missing specs.\n"
            )

        # Step 8: Generate response using Gemini.
        ranking_context_ms = (time.perf_counter() - ranking_context_start) * 1000
        if intent_type in {"CATEGORY_LIST", "CONFIRMATION"}:
            logger.info(
                "Performance | stage=ranking_and_context | duration_ms=%.2f | status=SKIPPED | intent=%s | context_chars=%d",
                ranking_context_ms,
                intent_type,
                len(context),
            )
        else:
            logger.info(
                "Performance | stage=ranking_and_context | duration_ms=%.2f | status=SUCCESS | candidates=%d | context_chars=%d",
                ranking_context_ms,
                len(products),
                len(context),
            )

        has_explicit_mandatory_failure = bool(
            answerability_result
            and answerability_result.get("status") is not None
            and answerability_result.get("requested_attributes")
            and not products
        )

        chat_had_error = False
        # Only CATEGORY_LIST and CATALOG_REQUEST require category selection
        # without a global fallback; search intents fall back to global retrieval.
        if (
            category_selection_failed
            and intent_type in {"CATEGORY_LIST", "CATALOG_REQUEST"}
        ):
            chat_had_error = True
            logger.warning(
                "Query failed | stage=category_selection | intent_type=%s",
                intent_type,
            )

            answer = (
                "I couldn't identify relevant product categories right now "
                "due to a temporary category selection error. Please try again."
            )
            logger.warning(
                "Performance | stage=response_generation | duration_ms=0.00 | status=SKIPPED | reason=category_selection_failed | intent=%s",
                intent_type,
            )

        elif relevance_validation_failed and not products:
            chat_had_error = True
            logger.warning(
                "Query failed | stage=relevance_validation | intent_type=%s",
                intent_type,
            )

            answer = (
                "I couldn't validate product relevance right now "
                "due to a temporary validation error. Please try again."
            )
            logger.warning(
                "Performance | stage=response_generation | duration_ms=0.00 | status=SKIPPED | reason=relevance_validation_failed | intent=%s",
                intent_type,
            )

        elif (
            answerability_result
            and answerability_result.get("status") is None
            and not products
        ):
            chat_had_error = True
            logger.warning(
                "Query failed | stage=answerability_validation | intent_type=%s",
                intent_type,
            )

            answer = (
                "I couldn't verify the requested product specifications "
                "right now due to a temporary validation error. "
                "Please try again."
            )
            logger.warning(
                "Performance | stage=response_generation | duration_ms=0.00 | status=SKIPPED | reason=answerability_validation_failed | intent=%s",
                intent_type,
            )

        elif missing_previous_context:

            if intent_type == "PRODUCT_COMPARISON":
                answer = (
                    "There are no products available to compare. "
                    "Please search for products first."
                )
            else:
                answer = (
                    "There are no previous products in this conversation yet. "
                    "Please search for products first."
                )
            logger.info(
                "Performance | stage=response_generation | duration_ms=0.00 | status=SKIPPED | reason=missing_previous_context | intent=%s",
                intent_type,
            )

        elif has_explicit_mandatory_failure:

            answer = (
                "I couldn't find any products that satisfy all "
                "the mandatory conditions in your request. "
                "You can try relaxing one or more conditions."
            )
            logger.info(
                "Performance | stage=response_generation | duration_ms=0.00 | status=SKIPPED | reason=mandatory_condition_failure | intent=%s",
                intent_type,
            )

        elif intent_type == "PRODUCT_COMPARISON" and not products:

            answer = (
                "There are no products available to compare. "
                "Please search for products first."
            )
            logger.info(
                "Performance | stage=response_generation | duration_ms=0.00 | status=SKIPPED | reason=empty_comparison_products | intent=%s",
                intent_type,
            )

        elif (
            intent_type in {
                "PRODUCT_SEARCH",
                "FILTER_SEARCH",
                "FOLLOW_UP",
                "PRODUCT_DETAILS",
                "CATALOG_REQUEST",
            }
            and not products
        ):

            answer = (
                "I couldn't retrieve any products matching your "
                "request from the available dataset. Please try "
                "a different search or relax your filters."
            )
            logger.info(
                "Performance | stage=response_generation | duration_ms=0.00 | status=SKIPPED | reason=empty_retrieval | intent=%s",
                intent_type,
            )

        elif intent_type == "CATEGORY_LIST" and not selected_categories:

            answer = (
                "I couldn't find matching product categories in the "
                "available dataset for your request. Please try describing "
                "what you are looking for differently."
            )
            logger.info(
                "Performance | stage=response_generation | duration_ms=0.00 | status=SKIPPED | reason=empty_categories | intent=%s",
                intent_type,
            )

        else:
            resp_start = time.perf_counter()
            answer = generate_chatbot_response(
                user_query=user_query,
                product_context=context,
                conversation_history=conversation_history,
                products=products
            )
            resp_ms = (time.perf_counter() - resp_start) * 1000
            logger.info(
                "Performance | stage=response_generation | duration_ms=%.2f | status=SUCCESS | intent=%s | answer_chars=%d",
                resp_ms,
                intent_type,
                len(answer) if isinstance(answer, str) else 0,
            )

        mem_start = time.perf_counter()
        session_memory.add_turn(
            user_message=user_query,
            assistant_response=answer,
            products=products
        )
        mem_ms = (time.perf_counter() - mem_start) * 1000
        logger.info(
            "Performance | stage=memory_update | duration_ms=%.2f | status=SUCCESS | turns=%d | memory_products=%d",
            mem_ms,
            session_memory.get_memory_size(),
            len(products),
        )

        chat_duration_ms = (time.perf_counter() - chat_start) * 1000
        chat_total_log = logger.warning if chat_had_error else logger.info
        chat_total_log(
            "Performance | stage=chat_total | duration_ms=%.2f | status=%s | intent=%s | branch=%s | cache=%s | candidates=%d",
            chat_duration_ms,
            "ERROR" if chat_had_error else "SUCCESS",
            intent_type,
            execution_branch,
            (cache_info or {}).get("status", "NONE"),
            len(products),
        )

        result = {
            "original_query": user_query,
            "rewritten_query": rewritten_query,
            "intent": intent,
            "intent_type": intent_type,
            "search_results": search_results,
            "products": products,
            "structured_data": structured_data,
            "context": context,
            "answer": answer,
            "conversation_history": conversation_history,
            "scope_status": scope_status,
            "clarification_needed": clarification_needed,
            "clarification_message": clarification_message,
            "preferences": preferences,
            "answerability": answerability_result,
            "execution_branch": execution_branch,
            "category_candidates": len(category_candidates),
            "selected_categories": selected_categories,
            "category_filtered_count": category_filtered_count,
            "memory_product_count": len(products),
            "cache": cache_info
        }

        print(
            f"\nStored conversation turns: "
            f"{session_memory.get_memory_size()}"
        )

        print(
            f"Products retained in memory: {len(products)}"
        )

        return result

    def clear_conversation(self):

        self.memory.clear_memory()

        print("\nConversation memory cleared!")


def main():

    chatbot = ProductChatbot()

    print("\nProduct Intelligence Chatbot is ready!")
    print("Type 'exit' to stop.")
    print("Type 'clear' to clear conversation memory.\n")

    while True:

        user_query = input("You: ").strip()

        if user_query.lower() in ["exit", "quit"]:

            print("\nChatbot stopped.")
            break

        if user_query.lower() == "clear":

            chatbot.clear_conversation()
            continue

        if not user_query:

            print("Please enter a valid question.\n")
            continue

        try:

            result = chatbot.chat(
                user_query=user_query,
                top_k=5
            )

            print("\n" + "=" * 60)
            print("CHATBOT RESPONSE")
            print("=" * 60)

            print(result["answer"])

            print("\n" + "=" * 60)
            print("CHATBOT EXECUTION SUMMARY")
            print("=" * 60)

            print("Detected Intent:", result.get("intent"))
            print("Detailed Intent:", result.get("intent_type"))
            print("Execution Branch:", result.get("execution_branch"))
            print("Category Candidates:", result.get("category_candidates"))
            print("Selected Categories:", result.get("selected_categories"))
            print("Products After Category Filtering:", result.get("category_filtered_count"))
            print("Products Retained in Memory:", result.get("memory_product_count"))

            print("ANSWERABILITY:", result.get("answerability"))
            print("PRODUCTS AFTER FILTERING:", len(result.get("products") or []))
            answerability = result.get("answerability") or {}

            print(
                "COVERAGE SAMPLE:",
                (answerability.get("product_coverage") or [])[:3]
            )

            print("=" * 60)

        except Exception as error:
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
