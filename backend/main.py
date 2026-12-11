
from pathlib import Path

from backend.retrieval_systems import (
    QueryProcessor,
    SemanticSearcher,
    MetadataRetriever,
    ContextBuilder
)

from backend.llm.response_generator import generate_chatbot_response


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

        # Check previously generated files
        self.check_required_files()

        # Initialize retrieval components only once
        print("\nLoading retrieval components...")

        self.query_processor = QueryProcessor()
        self.semantic_searcher = SemanticSearcher()
        self.metadata_retriever = MetadataRetriever()
        self.context_builder = ContextBuilder()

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
            raise ValueError("User query cannot be empty.")

        print("\n" + "=" * 60)
        print("USER QUERY")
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

    def generate_answer(self, user_query, product_context):

        # Step 5: LLM Response Generation
        print("\nStep 5: Gemini Response Generation")

        answer = generate_chatbot_response(
            user_query=user_query,
            product_context=product_context
        )

        return answer

    def chat(self, user_query, top_k=5):

        # Run the complete retrieval workflow
        result = self.retrieve(
            user_query=user_query,
            top_k=top_k
        )

        # Generate the final response using Gemini
        answer = self.generate_answer(
            user_query=result["query"],
            product_context=result["context"]
        )

        result["answer"] = answer

        return result


def main():

    # Initialize chatbot once
    chatbot = ProductChatbot()

    # Accept user queries
    print("\nProduct Intelligence Chatbot is ready!")
    print("Type 'exit' to stop.\n")

    while True:

        user_query = input("You: ").strip()

        if user_query.lower() in ["exit", "quit"]:
            print("\nChatbot stopped.")
            break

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
