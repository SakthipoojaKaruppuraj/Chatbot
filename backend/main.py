import re
import math
from pathlib import Path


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
    def _normalize_terms(text):

        if not isinstance(text, str):
            return []

        stopwords = {
            "show", "me", "find", "get", "give", "want",
            "looking", "for", "the", "a", "an", "and",
            "or", "with", "that", "which", "what", "are",
            "is", "have", "has", "having", "at", "least",
            "more", "than", "less", "under", "above",
            "below", "between", "best", "good", "top",
            "product", "products", "please", "can",
            "you", "recommend", "recommendation"
        }

        unit_terms = {
            "gb", "tb", "mb", "ram", "ssd", "hdd",
            "storage", "memory", "inch", "inches"
        }

        words = re.findall(r"[a-zA-Z0-9]+", text.lower())

        normalized = []

        for word in words:

            if word.isdigit():
                continue

            if word in stopwords or word in unit_terms:
                continue

            if len(word) > 3 and word.endswith("s"):
                word = word[:-1]

            normalized.append(word)

        return list(dict.fromkeys(normalized))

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

    def _rank_products(self, products, query):

        if not products:
            return []

        query_terms = self._normalize_terms(query)

        scored_products = []

        for product in products:

            title = str(product.get("title", "") or "")
            category = str(
                product.get("main_category", "") or ""
            )
            store = str(product.get("store", "") or "")

            description = str(
                product.get("description", "") or ""
            )

            title_terms = set(self._normalize_terms(title))
            category_terms = set(self._normalize_terms(category))
            store_terms = set(self._normalize_terms(store))
            description_terms = set(
                self._normalize_terms(description)
            )

            if query_terms:

                title_matches = sum(
                    1 for term in query_terms
                    if term in title_terms
                )

                category_matches = sum(
                    1 for term in query_terms
                    if term in category_terms
                )

                store_matches = sum(
                    1 for term in query_terms
                    if term in store_terms
                )

                description_matches = sum(
                    1 for term in query_terms
                    if term in description_terms
                )

                total_terms = len(query_terms)

                title_score = title_matches / total_terms
                category_score = category_matches / total_terms
                store_score = store_matches / total_terms
                description_score = (
                    description_matches / total_terms
                )

                relevance_score = (
                    0.70 * title_score
                    + 0.15 * category_score
                    + 0.05 * store_score
                    + 0.10 * description_score
                )

            else:
                relevance_score = 0.0

            rating = self._safe_float(
                product.get("average_rating")
            )

            rating_score = max(
                0.0,
                min(rating / 5.0, 1.0)
            )

            rating_count = self._safe_float(
                product.get("rating_number")
            )

            popularity_score = (
                math.log1p(max(0, rating_count))
                / math.log1p(100000)
            )

            popularity_score = min(
                popularity_score,
                1.0
            )

            final_score = (
                0.65 * relevance_score
                + 0.25 * rating_score
                + 0.10 * popularity_score
            )

            scored_products.append(
                (final_score, product)
            )

        scored_products.sort(
            key=lambda item: item[0],
            reverse=True
        )

        print("\nFinal Multi-Factor Product Ranking:")

        for index, (score, product) in enumerate(
            scored_products[:5], 1
        ):

            print(
                f"{index}. "
                f"{product.get('title', 'Unknown')[:80]} "
                f"| Score: {score:.4f} "
                f"| Rating: "
                f"{product.get('average_rating', 'Unknown')} "
                f"| Reviews: "
                f"{product.get('rating_number', 'Unknown')}"
            )

        return [
            product
            for score, product in scored_products
        ]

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
        )

        for index, product in enumerate(products, start=1):

            context += (
                f"{index}. {product.get('title', 'Unknown')}\n"
                f"Category: {product.get('main_category', 'Unknown')}\n"
                f"Rating: {product.get('average_rating', 'Unknown')}\n"
                f"Number of Ratings: "
                f"{product.get('rating_number', 'Unknown')}\n"
                f"Price: {product.get('price', 'Unavailable')}\n"
                f"Brand/Store: {product.get('store', 'Unknown')}\n\n"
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

        context = "Retrieved products relevant to the latest query:\n\n"

        for index, product in enumerate(products, start=1):

            context += (
                f"{index}. {product.get('title', 'Unknown')}\n"
                f"Category: {product.get('main_category', 'Unknown')}\n"
                f"Rating: {product.get('average_rating', 'Unknown')}\n"
                f"Number of Ratings: "
                f"{product.get('rating_number', 'Unknown')}\n"
                f"Price: {product.get('price', 'Unavailable')}\n"
                f"Brand/Store: {product.get('store', 'Unknown')}\n\n"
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
        semantic_description=None
    ):

        from copy import deepcopy

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("Query cannot be empty.")

        print("\n" + "=" * 60)
        print("QUERY SENT FOR RETRIEVAL")
        print("=" * 60)
        print(user_query)

        semantic_query = (
            semantic_description.strip()
            if isinstance(semantic_description, str)
            and semantic_description.strip()
            else user_query
        )

        print("\nSemantic Query Used for Embedding:")
        print(semantic_query)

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
            index_version=index_version
        )

        # Step 1: Check retrieval cache.
        cached_result = self.retrieval_cache.get(cache_key)

        if cached_result is not None:

            print("\n[RETRIEVAL CACHE] Using cached semantic results.")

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
        print("\nStep 1: Query Processing")

        query_embedding = self.query_processor.process_query(
            semantic_query
        )

        # Step 3: FAISS search.
        print("\nStep 2: Semantic Search")

        search_results = self.semantic_searcher.search(
            query_embedding,
            top_k=candidate_k
        )

        search_results = sorted(
            search_results,
            key=lambda result: result.get(
                "similarity_score", 0.0
            ),
            reverse=True
        )

        # Step 4: Metadata retrieval.
        print("\nStep 3: Metadata Retrieval")

        vector_ids = [
            result["vector_id"]
            for result in search_results
        ]

        products = self.metadata_retriever.retrieve_metadata(
            vector_ids
        )

        # Step 5: Deduplicate product chunks.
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

        print(
            f"\nUnique products after deduplication: {len(products)}"
        )

        # Step 6: Context preparation.
        print("\nStep 4: Context Preparation")

        context = self.context_builder.build_context(
            products,
            search_results
        )

        print("\nSimilarity Scores:")

        for result in search_results:
            print(result["similarity_score"])

        print("\nSemantic retrieval ranking completed!")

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
        self.retrieval_cache.set(
            cache_key,
            {
                "search_results": search_results,
                "products": products,
                "context": context
            }
        )

        return deepcopy(result)

    def chat(self, user_query, top_k=5, memory=None):

        session_memory = (
            memory if memory is not None else self.memory
        )
        cache_info = None

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("User query cannot be empty.")

        # Step 5: Retrieve conversation history.
        print("\nStep 5: Retrieving Conversation History")

        conversation_history = (
            session_memory.get_formatted_history()
        )

        # Step 6: Analyze the latest query.
        print("\nStep 6: Conversational Query Analysis")

        query_analysis = self.query_rewriter.analyze_query(
            user_query=user_query,
            conversation_history=conversation_history
        )

        scope_status = query_analysis.get(
            "scope_status",
            "AMBIGUOUS"
        )

        print("\nDetected Query Scope:")
        print(scope_status)

        if scope_status == "OUT_OF_SCOPE":

            answer = (
                "I'm SAGO, a product intelligence chatbot. "
                "I can help you search, explore, filter, and compare "
                "products available in my dataset. "
                "Please ask me a product-related question."
            )

        elif scope_status == "AMBIGUOUS":

            answer = (
                "I'm not sure I understood your request. "
                "Could you clarify what product or product-related "
                "information you are looking for?"
            )

        else:
            answer = None

        if answer is not None:

            return {
                "original_query": user_query,
                "rewritten_query": query_analysis.get(
                    "search_query", user_query
                ),
                "intent": query_analysis.get("intent"),
                "intent_type": query_analysis.get("intent_type"),
                "scope_status": scope_status,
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

        ranking_preference = query_analysis.get(
            "ranking_preference",
            "RECOMMENDED"
        )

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

        if intent_type == "PRODUCT_COMPARISON":

            previous_products = (
                session_memory.get_latest_products()
            )

            if (
                query_analysis.get("uses_previous_products", False)
                and previous_products
            ):

                print("\nStep 7: Reusing Products for Comparison")

                products = previous_products

                context = self._build_product_context(products)

            else:

                print(
                    "\nNo previous products available for comparison."
                )

                context = (
                    "No products are available for comparison. "
                    "Ask the user to search for products first."
                )

        
        elif intent_type in {"CATALOG_REQUEST", "CATEGORY_LIST"}:
            
            execution_branch = "CATALOGUE_INTELLIGENCE"

            print("\nStep 7: Intelligent Product Catalogue Retrieval")

            semantic_description = query_analysis.get(
                "semantic_description",
                rewritten_query
            )

            # 1. Retrieve relevant category paths using BGE.
            category_candidates = self.category_searcher.search(
                semantic_description,
                top_k=30
            )

            print("Category candidates:", len(category_candidates))

            # 2. Select relevant categories using Gemini.
            selected_categories = self.category_selector.select_categories(
                user_query,
                category_candidates
            )

            if not selected_categories:

                print(
                    "Category selection failed or returned no categories."
                )

                context = (
                    "No sufficiently relevant product categories "
                    "were identified for this catalogue request."
                )

                products = []

            else:

                print("\nSelected category paths:")

                for category in selected_categories:
                    print("-", category)

                # 3. Retrieve semantic product candidates.
                candidate_limit = min(
                    max(top_k * 100, 1000),
                    self.semantic_searcher.index.ntotal
                )

                semantic_result = self.retrieve(
                    user_query=rewritten_query,
                    top_k=candidate_limit,
                    semantic_description=semantic_description
                )
                cache_info = semantic_result.get("cache")

                search_results = semantic_result["search_results"]
                semantic_products = semantic_result["products"]

                product_ids = []
                semantic_scores = {}

                for product, result in zip(
                    semantic_products,
                    search_results
                ):

                    metadata = product.get("metadata") or {}
                    parent_asin = metadata.get("parent_asin")

                    if not parent_asin:
                        continue

                    product_id = str(parent_asin)

                    if product_id not in semantic_scores:
                        product_ids.append(product_id)

                    semantic_scores[product_id] = max(
                        semantic_scores.get(
                            product_id,
                            float("-inf")
                        ),
                        float(result.get("similarity_score", 0.0))
                    )

                print(
                    "\nUnique semantic catalogue candidates:",
                    len(product_ids)
                )

                # 4. Apply exact category paths and semantic product IDs.
                structured_data = (
                    self.structured_retriever.filter_products(
                        product_ids=product_ids,
                        category_paths=selected_categories,
                        limit=len(product_ids)
                    )
                )

                products = structured_data["products"]
                category_filtered_count = structured_data["total_matches"]

                print(
                    "Products after category filtering:",
                    structured_data["total_matches"]
                )

                # 5. Preserve semantic retrieval order.
                semantic_order = {
                    product_id: position
                    for position, product_id in enumerate(product_ids)
                }

                products.sort(
                    key=lambda product: semantic_order.get(
                        str(product.get("parent_asin", "")),
                        len(semantic_order)
                    )
                )

                for product in products:

                    product_id = str(product.get("parent_asin", ""))

                    product["semantic_score"] = semantic_scores.get(
                        product_id,
                        0.0
                    )

                # 6. Build catalogue response context.

                if intent_type == "CATEGORY_LIST":

                    candidate_counts = {
                        item["category_path"]: item["product_count"]
                        for item in category_candidates
                    }

                    context = (
                        "AVAILABLE PRODUCT CATEGORY PATHS:\n\n"
                        "The following are the exact category paths selected "
                        "from the product catalogue:\n\n"
                    )

                    for index, category in enumerate(
                        selected_categories,
                        start=1
                    ):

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

                    display_products = products[:20]

                    context = (
                        "Semantically retrieved and category-validated "
                        "product catalogue\n"
                        f"Matching retrieved products: {len(products)}\n"
                        f"Showing {len(display_products)} products:\n\n"
                    )

                    for index, product in enumerate(
                        display_products,
                        start=1
                    ):

                        context += (
                            f"{index}. {product['title']} "
                            f"({product['main_category']})\n"
                        )
            print("\nIntelligent catalogue retrieval completed!")


        elif intent_type in {"PRODUCT_SEARCH", "FILTER_SEARCH", "FOLLOW_UP"}:

            print(
                "\nStep 7: Semantic Retrieval"
                + (
                    " + Explicit Structured Filtering"
                    if intent_type == "FILTER_SEARCH"
                    else ""
                )
            )

            filters = dict(
                query_analysis.get("filters", {}) or {}
            )

            print("\nGemini Extracted Filters:")
            print(filters)

            # Retrieve a larger semantic candidate set before applying
            # explicit constraints and selecting the final top_k.
            candidate_limit = min(
                max(top_k * 20, 100),
                self.semantic_searcher.index.ntotal
            )
            
            

            previous_products = session_memory.get_latest_products()

            if not previous_products:
                previous_products = session_memory.get_candidate_products()

            product_ids = None
            semantic_result = None
            semantic_scores = {}

            # Reuse prior products only for an explicit follow-up.
            if (
                query_analysis.get("uses_previous_products", False)
                and previous_products
            ):

                product_ids = []

                for product in previous_products:

                    metadata = product.get("metadata") or {}

                    parent_asin = (
                        metadata.get("parent_asin")
                        or product.get("parent_asin")
                    )

                    if parent_asin:
                        product_ids.append(str(parent_asin))

                product_ids = list(dict.fromkeys(product_ids))

                print(
                    "\nUsing previous products:",
                    len(product_ids)
                )

            else:

                print(
                    "\nRetrieving semantic candidates:",
                    candidate_limit
                )
                
                debug_text = (
                    "\n========== RETRIEVAL QUERY DEBUG ==========\n"
                    f"Original User Query: {user_query}\n"
                    f"Rewritten Query: {rewritten_query}\n"
                    f"Intent: {intent_type}\n"
                    f"Semantic Description: {query_analysis.get('semantic_description')}\n"
                    "==========================================\n"
                )

                print(debug_text)

                with open("retrieval_debug.txt", "w") as f:
                    f.write(debug_text)
                    
                semantic_result = self.retrieve(
                    user_query=rewritten_query,
                    top_k=candidate_limit,
                    semantic_description=query_analysis.get(
                        "semantic_description"
                    )
                )
                cache_info = semantic_result.get("cache")

                search_results = semantic_result["search_results"]

                # Preserve FAISS similarity scores for each product.
                semantic_scores = {}

                product_metadata = semantic_result["products"]

                for product, result in zip(product_metadata, search_results):

                    metadata = product.get("metadata") or {}
                    parent_asin = metadata.get("parent_asin")

                    if parent_asin:
                        product_id = str(parent_asin)
                        score = float(result.get("similarity_score", 0.0))

                        semantic_scores[product_id] = max(
                            semantic_scores.get(product_id, float("-inf")),
                            score
                        )

                product_ids = []

                for product in semantic_result["products"]:

                    metadata = product.get("metadata") or {}
                    parent_asin = metadata.get("parent_asin")

                    if parent_asin:
                        product_ids.append(str(parent_asin))

                product_ids = list(dict.fromkeys(product_ids))

                print(
                    "\nUnique semantic candidate products:",
                    len(product_ids)
                )

            # Do not apply Gemini's inferred category, keyword, or
            # product_type as strict title filters. FAISS handles
            # semantic product relevance. Apply only explicit
            # structured constraints extracted from the query.
            structured_filter_keys = [
                "min_rating",
                "max_rating",
                "min_rating_inclusive",
                "max_rating_inclusive",
                "min_price",
                "max_price",
                "min_price_inclusive",
                "max_price_inclusive"
            ]

            structured_filters = {
                key: filters[key]
                for key in structured_filter_keys
                if key in filters
                and (
                    key.endswith("_inclusive")
                    or filters[key] is not None
                )
            }

            print("\nApplying Explicit Structured Constraints:")
            print(structured_filters)
            
            print("\nDEBUG - Product IDs passed to structured retriever:")
            print(product_ids)

            if product_ids:
                debug_df = self.structured_retriever.df

                debug_matches = debug_df[
                    debug_df["parent_asin"].astype(str).isin(product_ids)
                ]

                print("\nDEBUG - Previous products found in CSV:")
                print(
                    debug_matches[
                        ["parent_asin", "title", "price"]
                    ].to_string(index=False)
                )

            structured_data = (
                self.structured_retriever.filter_products(
                    **structured_filters,
                    product_ids=product_ids,
                    limit=candidate_limit
                )
            )

            products = structured_data["products"]

            # Attach FAISS similarity scores to structured products.
            for product in products:

                product_id = str(product.get("parent_asin", ""))

                product["semantic_score"] = semantic_scores.get(
                    product_id,
                    0.0
                )

            # Restore FAISS semantic order.
            if semantic_result and product_ids:

                semantic_order = {
                    product_id: position
                    for position, product_id in enumerate(product_ids)
                }

                products.sort(
                    key=lambda product: semantic_order.get(
                        str(product.get("parent_asin", "")),
                        len(semantic_order)
                    )
                )

            # StructuredRetriever returns dataframe order. Restore
            # FAISS order for ordinary semantic product searches.
            if semantic_result and product_ids:

                semantic_order = {
                    product_id: position
                    for position, product_id in enumerate(product_ids)
                }

                products.sort(
                    key=lambda product: semantic_order.get(
                        str(product.get("parent_asin", "")),
                        len(semantic_order)
                    )
                )

            print("\nStructured retrieval completed.")
            print(
                "Products satisfying explicit constraints:",
                structured_data["total_matches"]
            )

        else:

            print(
                f"\nUnsupported intent type: {intent_type}. "
                "Using semantic product search as fallback."
            )

            semantic_result = self.retrieve(
                user_query=rewritten_query,
                top_k=max(top_k * 20, 100),
                semantic_description=query_analysis.get(
                    "semantic_description"
                )
            )
            cache_info = semantic_result.get("cache")

            search_results = semantic_result["search_results"]

            product_ids = []

            for product in semantic_result["products"]:

                metadata = product.get("metadata") or {}
                parent_asin = metadata.get("parent_asin")

                if parent_asin:
                    product_ids.append(str(parent_asin))

            structured_data = (
                self.structured_retriever.filter_products(
                    product_ids=list(dict.fromkeys(product_ids)),
                    limit=max(top_k * 20, 100)
                )
            )

            products = structured_data["products"]

        # Step 7.5: Answerability Validation.
        if products and intent_type not in {
            "CATEGORY_LIST",
            "CATALOG_REQUEST"
        }:

            print("\nStep 7.5: Answerability Validation")

            original_product_count = len(products)

            answerability_result = (
                self.answerability_validator.validate_answerability(
                    user_query=user_query,
                    products=products,
                    ranking_preference=query_analysis.get("ranking_preference")
                )
            )

            print("\nAnswerability Result:")
            print(answerability_result)

            if answerability_result.get("status") is not None:

                print(
                    "\nApplying mandatory-condition filtering..."
                )

                matching_indices = answerability_result.get(
                    "matching_product_indices"
                )

                if matching_indices is not None:

                    matching_indices = {
                        index
                        for index in matching_indices
                        if isinstance(index, int)
                        and 0 <= index < original_product_count
                    }

                    products = [
                        product
                        for index, product in enumerate(products)
                        if index in matching_indices
                    ]

                    print(
                        "Products before mandatory filtering: "
                        f"{original_product_count}"
                    )

                    print(
                        "Products after mandatory filtering: "
                        f"{len(products)}"
                    )

                else:

                    print(
                        "Matching product indices unavailable. "
                        "Failing closed."
                    )
                    products = []

            else:

                print(
                    "Requirement extraction failed. "
                    "Failing closed."
                )
                products = []
                
        print("\n========== DEBUG: CANDIDATES BEFORE RELEVANCE VALIDATION ==========")
        print("Original User Query:", user_query)
        print("Intent:", intent_type)
        print("Candidate Count:", len(products))

        for i, product in enumerate(products[:15]):
            data = self.answerability_validator._get_product_data(product)

            print(
                f"\n{i} | Title: {data.get('title')}"
                f"\n  Main Category: {data.get('main_category')}"
                f"\n  Categories: {data.get('categories')}"
            )

        print("===================================================================\n")

        
        # Step 7.5.1: Product Relevance Validation.
        
        if intent_type in {"PRODUCT_SEARCH", "FILTER_SEARCH"}:

            print("\nStep 7.5.1: Product Relevance Validation")

            relevance_result = (
                self.answerability_validator.validate_product_relevance(
                    user_query=user_query,
                    products=products
                )
            )

            if relevance_result.get("status") == "SUCCESS":

                relevant_indices = set(
                    relevance_result.get(
                        "relevant_product_indices", []
                    )
                )

                products = [
                    product
                    for index, product in enumerate(products)
                    if index in relevant_indices
                ]

            else:
                print(
                    "Product relevance validation failed. "
                    "Failing closed: all candidates rejected."
                )
                products = []    
        

        
        # Step 7.6: Final Product Ranking and Context Preparation.

        if intent_type in {"PRODUCT_SEARCH", "FILTER_SEARCH"}:

            total_matches = (
                structured_data.get(
                    "total_matches", len(products)
                )
                if structured_data is not None
                else len(products)
            )

            validated_count = len(products)

            print("\nStep 7.6: Final Product Selection")

            if products:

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

                # 1. Semantic relevance ranking.
                semantic_values = [
                    get_number(
                        product.get("semantic_score"),
                        0.0
                    )
                    for product in original_products
                ]

                semantic_order = sorted(
                    range(product_count),
                    key=lambda i: semantic_values[i],
                    reverse=True
                )

                semantic_ranks = {
                    index: rank
                    for rank, index in enumerate(semantic_order)
                }

                # 2. Popularity ranking using logarithmic rating counts.
                popularity_values = [
                    get_number(
                        product.get("rating_number"),
                        0.0
                    )
                    for product in original_products
                ]

                popularity_order = sorted(
                    range(product_count),
                    key=lambda i: popularity_values[i],
                    reverse=True
                )

                popularity_ranks = {
                    index: rank
                    for rank, index in enumerate(popularity_order)
                }

                # 3. Calculate the recommendation score.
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

                    rating = get_number(
                        product.get("average_rating")
                    )

                    if rating is not None:
                        rating_score = max(
                            0.0,
                            min(rating, 5.0)
                        ) / 5.0
                    else:
                        rating_score = 0.5

                    recommendation_score = (
                        0.45 * semantic_score
                        + 0.35 * rating_score
                        + 0.20 * popularity_score
                    )

                    scored_products.append(
                        (
                            recommendation_score,
                            index,
                            product
                        )
                    )

                # 4. Apply the requested ranking preference.
                print(f"\nApplying Ranking Mode: {ranking_preference}")

                if ranking_preference == "HIGHEST_RATED":

                    scored_products.sort(
                        key=lambda item: (
                            get_number(
                                item[2].get("average_rating")
                            ) is None,
                            -(
                                get_number(
                                    item[2].get("average_rating")
                                ) or 0.0
                            ),
                            item[1]
                        )
                    )

                elif ranking_preference == "MOST_POPULAR":

                    scored_products.sort(
                        key=lambda item: (
                            get_number(
                                item[2].get("rating_number")
                            ) is None,
                            -(
                                get_number(
                                    item[2].get("rating_number")
                                ) or 0.0
                            ),
                            item[1]
                        )
                    )

                elif ranking_preference == "LOWEST_PRICE":

                    scored_products.sort(
                        key=lambda item: (
                            get_price(
                                item[2].get("price")
                            ) is None,
                            get_price(
                                item[2].get("price")
                            ) or 0.0,
                            item[1]
                        )
                    )

                else:
                    # RECOMMENDED: Preserve the existing weighted score.
                    scored_products.sort(
                        key=lambda item: (
                            -item[0],
                            item[1]
                        )
                    )

                print("\nTop Recommendation Scores:")

                for score, _, product in scored_products[:top_k]:

                    print(
                        f"{product.get('title', 'Unknown product')[:80]} "
                        f"| Score: {score:.4f} "
                        f"| Rating: {product.get('average_rating')} "
                        f"| Ratings: {product.get('rating_number')}"
                    )

                # 5. Select the final products.
                products = [
                    item[2]
                    for item in scored_products[:top_k]
                ]
                
                # Update candidate pool using the final displayed products.
                if (
                    intent_type in {"PRODUCT_SEARCH", "FILTER_SEARCH"}
                    and not query_analysis.get("uses_previous_products", False)
                ):
                    session_memory.set_candidate_products(products)

                    print(
                        "\nCandidate pool updated:",
                        len(session_memory.get_candidate_products())
                    )

            else:
                products = []

            if structured_data is not None:

                structured_data["products"] = products
                structured_data["returned_count"] = len(products)
                structured_data["validated_count"] = validated_count

            print(
                f"\nSemantic/structured candidates: {total_matches}"
            )

            print(
                f"Products after validation: {validated_count}"
            )

            print(
                f"Products sent to Gemini: {len(products)}"
            )

            if intent_type == "FILTER_SEARCH":

                context = self._build_filter_context(
                    products=products,
                    total_matches=total_matches,
                    validated_count=validated_count
                )

            else:

                context = self._build_product_context(products)

        elif intent_type not in {
            "CATEGORY_LIST",
            "CATALOG_REQUEST",
            "PRODUCT_COMPARISON"
        }:

            context = self._build_product_context(products)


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

            context += (
                "\nUse these validation results when answering. "
                "Do not invent missing product specifications. "
                "Clearly explain when requested information "
                "is unavailable.\n"
            )

        # Step 8: Generate response using Gemini.
        print("\nStep 8: Gemini Response Generation")

        if intent_type == "PRODUCT_COMPARISON" and not products:

            answer = (
                "There are no products available to compare. "
                "Please search for products first."
            )

        elif (
            intent_type in {"PRODUCT_SEARCH", "FILTER_SEARCH"}
            and not products
        ):

            answer = (
                "I couldn't retrieve any products matching your "
                "request from the available dataset. Please try "
                "a different search or relax your filters."
            )

        elif (
            answerability_result
            and answerability_result.get("status") is not None
            and not products
        ):

            answer = (
                "I couldn't find any products that satisfy all "
                "the mandatory conditions in your request. "
                "You can try relaxing one or more conditions."
            )

        else:

            answer = generate_chatbot_response(
                user_query=user_query,
                product_context=context,
                conversation_history=conversation_history,
                products=products
            )

        # Step 9: Update conversation memory.
        print("\nStep 9: Updating Conversation Memory")

        session_memory.add_turn(
            user_message=user_query,
            assistant_response=answer,
            products=products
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
            print("DEBUG SUMMARY")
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
