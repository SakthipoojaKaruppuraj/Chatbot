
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

from backend.memory import ConversationMemory
from backend.llm import generate_chatbot_response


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

        session_memory = memory if memory is not None else session_memory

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

        intent = query_analysis["intent"]
        rewritten_query = query_analysis["search_query"]

        print("\nOriginal Query:")
        print(user_query)

        print("\nDetected Intent:")
        print(intent)

        print("\nRewritten Query:")
        print(rewritten_query)

        # Step 3: Decide whether to reuse products or search again
        if intent == "FOLLOW_UP":

            previous_products = session_memory.get_latest_products()

        else:
            previous_products = []

        if previous_products:

            print("\nStep 7: Reusing Previously Retrieved Products")

            products = previous_products

            search_results = []

            context = self.context_builder.build_context(
                products
            )

            print("Previous product records reused successfully!")

        else:

            print("\nStep 7: Performing Product Retrieval")

            result = self.retrieve(
                user_query=rewritten_query,
                top_k=top_k
            )

            products = result["products"]
            search_results = result["search_results"]
            context = result["context"]

        # Step 4: Generate response using Gemini
        print("\nStep 8: Gemini Response Generation")

        answer = generate_chatbot_response(
            user_query=user_query,
            product_context=context,
            conversation_history=conversation_history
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
            "search_results": search_results,
            "products": products,
            "context": context,
            "answer": answer,
            "conversation_history": conversation_history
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
