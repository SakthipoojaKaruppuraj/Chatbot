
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

        # Initialize retrieval components
        print("\nLoading retrieval components...")

        self.query_processor = QueryProcessor()
        self.semantic_searcher = SemanticSearcher()
        self.metadata_retriever = MetadataRetriever()
        self.context_builder = ContextBuilder()

        # Initialize structured retriever
        print("\nLoading structured product dataset...")
        self.structured_retriever = StructuredRetriever()

        self.filter_extractor = FilterExtractor()

        # Initialize query analyzer
        print("\nInitializing conversational query analyzer...")

        self.query_rewriter = ConversationalQueryRewriter()

        # Initialize memory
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

    def retrieve(self, user_query, top_k=5):

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("Query cannot be empty.")

        print("\n" + "=" * 60)
        print("QUERY SENT FOR RETRIEVAL")
        print("=" * 60)

        print(user_query)

        # Step 1: Query Processing
        print("\nStep 1: Query Processing")

        query_embedding = self.query_processor.process_query(
            user_query
        )

        # Step 2: Semantic Search
        print("\nStep 2: Semantic Search")

        search_results = self.semantic_searcher.search(
            query_embedding,
            top_k=top_k
        )

        # Step 3: Metadata Retrieval
        print("\nStep 3: Metadata Retrieval")

        vector_ids = [
            result["vector_id"]
            for result in search_results
        ]

        products = self.metadata_retriever.retrieve_metadata(
            vector_ids
        )

        # Step 4: Context Preparation
        print("\nStep 4: Context Preparation")

        context = self.context_builder.build_context(
            products
        )

        print("\nRetrieval workflow completed successfully!")

        return {
            "query": user_query,
            "search_results": search_results,
            "products": products,
            "context": context
        }

    def chat(self, user_query, top_k=5, memory=None):

        session_memory = memory if memory is not None else self.memory

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("User query cannot be empty.")

        # Step 1: Retrieve conversation history
        print("\nStep 5: Retrieving Conversation History")

        conversation_history = session_memory.get_formatted_history()

        # Step 2: Analyze the latest query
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
                "rewritten_query": query_analysis["search_query"],
                "intent": query_analysis["intent"],
                "intent_type": query_analysis["intent_type"],
                "scope_status": scope_status,
                "search_results": [],
                "products": [],
                "structured_data": None,
                "context": "",
                "answer": answer,
                "conversation_history": conversation_history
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
        
        # Step 3: Select the appropriate retrieval strategy

        search_results = []
        products = []
        structured_data = None

        if intent_type == "PRODUCT_COMPARISON":

            previous_products = session_memory.get_latest_products()

            if (
                query_analysis.get("uses_previous_products", False)
                and previous_products
            ):
                print("\nStep 7: Reusing Products for Comparison")

                products = previous_products
                context = self.context_builder.build_context(products)

            else:
                print("\nNo previous products available for comparison.")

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

            print("Category information retrieved successfully!")

        elif intent_type == "CATALOG_REQUEST":

            print("\nStep 7: Retrieving Product Catalogue")

            structured_data = (
                self.structured_retriever.get_product_catalog(
                    limit=20,
                    offset=0
                )
            )

            context = (
                f"Product catalogue\n"
                f"Total distinct products: "
                f"{structured_data['total_products']}\n"
                f"Showing first {len(structured_data['products'])} "
                f"products:\n\n"
            )

            for index, product in enumerate(
                structured_data["products"], start=1
            ):
                context += (
                    f"{index}. {product['title']} "
                    f"({product['main_category']})\n"
                )

            print("Product catalogue retrieved successfully!")

        
        elif intent_type == "FILTER_SEARCH":

            print("\nStep 7: Performing Structured Product Filtering")

         
            # Use the structured filters understood by Gemini
            filters = query_analysis.get("filters", {})

            # Avoid treating a product type as a dataset category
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

            # Check whether Gemini identified a previous-product reference
            previous_products = session_memory.get_latest_products()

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

                product_ids = list(dict.fromkeys(product_ids))

                print(
                    "\nFiltering previously retrieved products:",
                    len(product_ids)
                )


            # Retrieve matching products
            structured_data = self.structured_retriever.filter_products(
                **filters,
                product_ids=product_ids,
                limit=top_k
            )

            products = structured_data["products"]

            # Prepare context for Gemini
            if products:

                context = "Products matching the requested filters:\n\n"

                for index, product in enumerate(products, start=1):

                    context += (
                        f"{index}. {product['title']}\n"
                        f"Category: {product['main_category']}\n"
                        f"Rating: {product['average_rating']}\n"
                        f"Price: {product['price']}\n"
                        f"Brand/Store: {product['store']}\n\n"
                    )

                context += (
                    f"Total matching products: "
                    f"{structured_data['total_matches']}\n"
                )

            else:

                context = (
                    "No products were found matching the requested filters. "
                    "Inform the user that no matching products were found."
                )

            print(
                f"Structured filtering completed. "
                f"Matches: {structured_data['total_matches']}"
            )


        else:

            previous_products = []

            if intent == "FOLLOW_UP":
                previous_products = (
                    session_memory.get_latest_products()
                )

            if previous_products:

                print("\nStep 7: Reusing Previously Retrieved Products")

                products = previous_products

                context = self.context_builder.build_context(
                    products
                )

                print("Previous product records reused successfully!")

            else:

                print("\nStep 7: Performing FAISS Product Retrieval")

                result = self.retrieve(
                    user_query=rewritten_query,
                    top_k=top_k
                )

                products = result["products"]
                search_results = result["search_results"]
                context = result["context"]

        # Step 4: Generate response using Gemini
        print("\nStep 8: Gemini Response Generation")

        if intent_type == "PRODUCT_COMPARISON" and not products:

            answer = (
                "There are no products available to compare. "
                "Please search for products first."
            )

        else:

            answer = generate_chatbot_response(
                user_query=user_query,
                product_context=context,
                conversation_history=conversation_history,
                products=products
            )

        # Step 5: Update conversation memory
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
            "scope_status": scope_status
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
