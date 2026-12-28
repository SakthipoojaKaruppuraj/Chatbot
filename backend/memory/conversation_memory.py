import threading
from collections import deque
from copy import deepcopy


class ConversationMemory:

    def __init__(self, max_turns=5):
        self.max_turns = max_turns
        self.conversation_history = deque(maxlen=max_turns)
        self.candidate_products = []
        self._lock = threading.RLock()

    def add_turn(
        self,
        user_message,
        assistant_response,
        products=None
    ):
        with self._lock:
            self.conversation_history.append({
                "user": user_message,
                "assistant": assistant_response,
                "products": deepcopy(products) if products else []
            })

    def get_history(self):
        with self._lock:
            return deepcopy(list(self.conversation_history))

    def get_formatted_history(self):
        with self._lock:
            if not self.conversation_history:
                return "No previous conversation."

            formatted_history = []

            for turn in self.conversation_history:
                formatted_history.append(f"User: {turn['user']}")
                formatted_history.append(f"Assistant: {turn['assistant']}")

            return "\n".join(formatted_history)

    def get_latest_products(self):
        with self._lock:
            for turn in reversed(self.conversation_history):
                if turn["products"]:
                    return deepcopy(turn["products"])

            return []

    def set_candidate_products(self, products):
        with self._lock:
            self.candidate_products = deepcopy(products) if products else []

    def get_candidate_products(self):
        with self._lock:
            return deepcopy(self.candidate_products)

    def clear_memory(self):
        with self._lock:
            self.conversation_history.clear()
            self.candidate_products.clear()

    def get_memory_size(self):
        with self._lock:
            return len(self.conversation_history)

    def snapshot(self):
        with self._lock:
            return (
                deepcopy(list(self.conversation_history)),
                deepcopy(self.candidate_products),
            )

    def restore_snapshot(self, state):
        turns, candidates = state
        with self._lock:
            self.conversation_history = deque(turns, maxlen=self.max_turns)
            self.candidate_products = deepcopy(candidates)

    def hydrate_from_history(self, history):
        with self._lock:
            self.conversation_history.clear()
            latest_products = []

            for turn in history:
                products = deepcopy(turn.get("products") or [])
                self.conversation_history.append({
                    "user": turn["user"],
                    "assistant": turn["assistant"],
                    "products": products,
                })
                if products:
                    latest_products = products

            self.candidate_products = deepcopy(latest_products)
