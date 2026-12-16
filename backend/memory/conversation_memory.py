
from collections import deque


class ConversationMemory:

    def __init__(self, max_turns=5):

        self.max_turns = max_turns
        self.conversation_history = deque(maxlen=max_turns)
        self.candidate_products = []

    def add_turn(
        self,
        user_message,
        assistant_response,
        products=None
    ):

        self.conversation_history.append({
            "user": user_message,
            "assistant": assistant_response,
            "products": products or []
        })

    def get_history(self):

        return list(self.conversation_history)

    def get_formatted_history(self):

        if not self.conversation_history:
            return "No previous conversation."

        formatted_history = []

        for turn in self.conversation_history:

            formatted_history.append(
                f"User: {turn['user']}"
            )

            formatted_history.append(
                f"Assistant: {turn['assistant']}"
            )

        return "\n".join(formatted_history)

    def get_latest_products(self):

        # Find the most recent turn containing products
        for turn in reversed(self.conversation_history):

            if turn["products"]:
                return turn["products"]

        return []
    
    def set_candidate_products(self, products):

        self.candidate_products = list(products or [])

    def get_candidate_products(self):

        return self.candidate_products

    def clear_memory(self):

        self.conversation_history.clear()
        self.candidate_products.clear()

    def get_memory_size(self):

        return len(self.conversation_history)


if __name__ == "__main__":

    memory = ConversationMemory(max_turns=5)

    sample_products = [
        {
            "metadata": {
                "parent_asin": "B01LZV6TYQ",
                "title": "OontZ Angle 3 Plus",
                "average_rating": "4.5",
                "price": "29.99"
            }
        }
    ]

    memory.add_turn(
        "Suggest Bluetooth speakers.",
        "Here are some recommendations.",
        products=sample_products
    )

    memory.add_turn(
        "Which one has the highest rating?",
        "OontZ Angle 3 Plus has a rating of 4.5.",
        products=sample_products
    )

    print("\nConversation History:")
    print(memory.get_formatted_history())

    print("\nStored Conversation Turns:")
    print(memory.get_memory_size())

    print("\nPreviously Retrieved Products:")
    print(memory.get_latest_products())
