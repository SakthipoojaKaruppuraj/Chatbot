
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

from backend.retrieval_systems.filter_extractor import FilterExtractor

from backend.retrieval_systems.answerability_validator import (
    AnswerabilityValidator
)


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

REQUIRED_FILES = [
    DATA_DIR / "product_index.faiss",
    DATA_DIR / "metadata_offsets.npy",
    DATA_DIR / "embedding_metadata.jsonl"
]


class ProductChatbot:

    def __init__(self):

        print("\nInitializing Product Chatbot...")

        self.check_required_files()

        print("\nLoading retrieval components...")

        self.query_processor = QueryProcessor()
        self.semantic_searcher = SemanticSearcher()
        self.metadata_retriever = MetadataRetriever()
        self.context_builder = ContextBuilder()

        print("\nLoading structured product dataset...")

        self.structured_retriever = StructuredRetriever()
        self.filter_extractor = FilterExtractor()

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

            # Include available product information for relevance.
            title_terms = set(
                self._normalize_terms(title)
            )

            category_terms = set(
                self._normalize_terms(category)
            )

            store_terms = set(
                self._normalize_terms(store)
            )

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

                # Product title receives the highest relevance weight.
                relevance_score = (
                    0.70 * title_score
                    + 0.15 * category_score
                    + 0.05 * store_score
                    + 0.10 * description_score
                )

            else:

                relevance_score = 0.0

            # Rating score: normalize rating to a 0-1 range.
            rating = self._safe_float(
                product.get("average_rating")
            )

            rating_score = max(
                0.0,
                min(rating / 5.0, 1.0)
            )

            # Popularity score: use logarithmic scaling.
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

            # Final multi-factor ranking score.
            final_score = (
                0.65 * relevance_score
                + 0.25 * rating_score
                + 0.10 * popularity_score
            )

            scored_products.append(
                (final_score, product)
            )

        # Highest score first.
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
                f"Total dataset matches before validation: "
                f"{total_matches}"
            )

        context = (
            "Top relevant products matching the requested filters:\n\n"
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
            f"Total matching products before answerability validation: "
            f"{total_matches}\n"
            f"Products remaining after validation: {validated_count}\n"
            f"Products shown below: {len(products)}\n\n"
            "Only recommend products included in the product list above. "
            "Do not invent product details."
        )

        return context

    def retrieve(self, user_query, top_k=5):

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("Query cannot be empty.")

        print("\n" + "=" * 60)
        print("QUERY SENT FOR RETRIEVAL")
        print("=" * 60)

        print(user_query)

        print("\nStep 1: Query Processing")

        query_embedding = self.query_processor.process_query(
            user_query
        )

        print("\nStep 2: Semantic Search")

        search_results = self.semantic_searcher.search(
            query_embedding,
            top_k=top_k
        )

        search_results = sorted(
            search_results,
            key=lambda result: result.get(
                "similarity_score", 0.0
            ),
            reverse=True
        )

        print("\nStep 3: Metadata Retrieval")

        vector_ids = [
            result["vector_id"]
            for result in search_results
        ]

        products = self.metadata_retriever.retrieve_metadata(
            vector_ids
        )

        print("\nStep 4: Context Preparation")

        context = self.context_builder.build_context(
            products,
            search_results
        )

        print("\nSimilarity Scores:")

        for result in search_results:
            print(result["similarity_score"])

        print("\nSemantic retrieval ranking completed!")

        return {
            "query": user_query,
            "search_results": search_results,
            "products": products,
            "context": context
        }

    def chat(self, user_query, top_k=5, memory=None):

        session_memory = (
            memory if memory is not None else self.memory
        )

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("User query cannot be empty.")

        # Step 5: Retrieve conversation history
        print("\nStep 5: Retrieving Conversation History")

        conversation_history = (
            session_memory.get_formatted_history()
        )

        # Step 6: Analyze the latest query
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

        intent = query_analysis["intent"]

        intent_type = query_analysis.get(
            "intent_type",
            "PRODUCT_SEARCH"
        )

        rewritten_query = query_analysis["search_query"]

        print("\nOriginal Query:")
        print(user_query)

        print("\nDetected Intent:")
        print(intent)

        print("\nDetailed Intent:")
        print(intent_type)

        print("\nRewritten Query:")
        print(rewritten_query)

        # Step 7: Select retrieval strategy
        search_results = []
        products = []
        structured_data = None
        context = ""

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

                context = self.context_builder.build_context(
                    products
                )

            else:

                print(
                    "\nNo previous products available for comparison."
                )

                context = (
                    "No products are available for comparison. "
                    "Ask the user to search for products first."
                )

        elif intent_type == "CATEGORY_LIST":

            print("\nStep 7: Retrieving Product Categories")

            structured_data = (
                self.structured_retriever.get_category_summary()
            )

            context = (
                f"Available product categories: "
                f"{structured_data['total_categories']}\n\n"
            )

            for item in structured_data["categories"]:

                context += (
                    f"- {item['category']}: "
                    f"{item['product_count']} products\n"
                )

            print(
                "Category information retrieved successfully!"
            )

        elif intent_type == "CATALOG_REQUEST":

            print("\nStep 7: Retrieving Product Catalogue")

            structured_data = (
                self.structured_retriever.get_product_catalog(
                    limit=20,
                    offset=0
                )
            )

            context = (
                "Product catalogue\n"
                f"Total distinct products: "
                f"{structured_data['total_products']}\n"
                f"Showing first {len(structured_data['products'])} "
                "products:\n\n"
            )

            for index, product in enumerate(
                structured_data["products"],
                start=1
            ):

                context += (
                    f"{index}. {product['title']} "
                    f"({product['main_category']})\n"
                )

            print(
                "Product catalogue retrieved successfully!"
            )

        elif intent_type == "FILTER_SEARCH":

            print(
                "\nStep 7: Performing Structured Product Filtering"
            )

            filters = query_analysis.get("filters", {}) or {}

            category = filters.get("category")
            keyword = filters.get("keyword")

            if category and keyword:

                normalized_category = category.strip().lower()
                normalized_keyword = keyword.strip().lower()

                if (
                    normalized_category == normalized_keyword
                    or normalized_category.rstrip("s")
                    == normalized_keyword.rstrip("s")
                ):

                    filters["category"] = None

            print("\nGemini Extracted Filters:")
            print(filters)

            previous_products = (
                session_memory.get_latest_products()
            )

            product_ids = None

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

                product_ids = list(
                    dict.fromkeys(product_ids)
                )

                print(
                    "\nFiltering previously retrieved products:",
                    len(product_ids)
                )

            candidate_limit = max(top_k, 100)

            structured_data = (
                self.structured_retriever.filter_products(
                    **filters,
                    product_ids=product_ids,
                    limit=candidate_limit
                )
            )

            products = structured_data["products"]

            print(
                "Structured filtering completed. "
                f"Matches: {structured_data['total_matches']}"
            )

        else:

            previous_products = []

            if intent == "FOLLOW_UP":

                previous_products = (
                    session_memory.get_latest_products()
                )

            if previous_products:

                print(
                    "\nStep 7: Reusing Previously Retrieved Products"
                )

                products = previous_products

                context = self.context_builder.build_context(
                    products
                )

                print(
                    "Previous product records reused successfully!"
                )

            else:

                print(
                    "\nStep 7: Performing FAISS Product Retrieval"
                )

                result = self.retrieve(
                    user_query=rewritten_query,
                    top_k=top_k
                )

                products = result["products"]
                search_results = result["search_results"]
                context = result["context"]

        # Step 7.5: Answerability Validation
        answerability_result = None

        if products and intent_type not in {
            "CATEGORY_LIST",
            "CATALOG_REQUEST"
        }:

            print("\nStep 7.5: Answerability Validation")

            original_product_count = len(products)

            answerability_result = (
                self.answerability_validator.validate_answerability(
                    user_query=user_query,
                    products=products
                )
            )

            print("\nAnswerability Result:")
            print(answerability_result)

            # Mandatory-condition filtering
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
                        "Original products retained."
                    )

            else:

                print(
                    "Requirement extraction failed. "
                    "Original products retained."
                )

        # Step 7.6: Final product ranking and selection
        if intent_type == "FILTER_SEARCH":

            total_matches = (
                structured_data.get(
                    "total_matches", len(products)
                )
                if structured_data is not None
                else len(products)
            )

            validated_count = len(products)

            print(
                "\nStep 7.6: Ranking Validated Products"
            )

            # Rank only products that passed mandatory validation.
            products = self._rank_products(
                products,
                query=rewritten_query
            )

            # Select the top-k products after ranking.
            products = products[:top_k]

            if structured_data is not None:

                structured_data["products"] = products
                structured_data["returned_count"] = len(products)
                structured_data["validated_count"] = validated_count

            print("\nFinal Product Selection:")
            print(f"Total dataset matches: {total_matches}")
            print(f"Products after validation: {validated_count}")
            print(f"Products sent to Gemini: {len(products)}")

            context = self._build_filter_context(
                products=products,
                total_matches=total_matches,
                validated_count=validated_count
            )

        else:

            # Rebuild context after mandatory filtering.
            if (
                answerability_result
                and answerability_result.get("status") is not None
            ):

                if products:

                    context = self.context_builder.build_context(
                        products
                    )

                else:

                    context = (
                        "No retrieved products satisfy all the "
                        "mandatory conditions specified by the user. "
                        "Do not recommend products that failed "
                        "these conditions. Clearly inform the user "
                        "that no matching products were found."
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

            context += (
                "\nUse these validation results when answering. "
                "Do not invent missing product specifications. "
                "Clearly explain when requested information "
                "is unavailable.\n"
            )

        # Step 8: Generate response using Gemini
        print("\nStep 8: Gemini Response Generation")

        if intent_type == "PRODUCT_COMPARISON" and not products:

            answer = (
                "There are no products available to compare. "
                "Please search for products first."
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

        # Step 9: Update conversation memory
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
            "answerability": answerability_result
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

        except Exception as error:

            print("\nError processing your question:")
            print(error)


if __name__ == "__main__":
    main()
