import unittest

from backend.memory.conversation_memory import ConversationMemory


class TestConversationMemorySecurity(unittest.TestCase):

    def setUp(self):
        self.memory = ConversationMemory()

        self.products = [
            {
                "metadata": {
                    "parent_asin": "TEST123",
                    "title": "Test Product"
                }
            }
        ]

    def test_add_turn_defensive_copy(self):
        self.memory.add_turn("Question", "Answer", self.products)

        self.products[0]["metadata"]["title"] = "Modified"

        stored = self.memory.get_latest_products()
        self.assertEqual(
            stored[0]["metadata"]["title"],
            "Test Product"
        )

    def test_get_latest_products_defensive_copy(self):
        self.memory.add_turn("Question", "Answer", self.products)

        returned = self.memory.get_latest_products()
        returned[0]["metadata"]["title"] = "Modified"

        stored = self.memory.get_latest_products()
        self.assertEqual(
            stored[0]["metadata"]["title"],
            "Test Product"
        )

    def test_candidate_products_defensive_copy(self):
        self.memory.set_candidate_products(self.products)

        self.products[0]["metadata"]["title"] = "Modified"

        returned = self.memory.get_candidate_products()
        self.assertEqual(
            returned[0]["metadata"]["title"],
            "Test Product"
        )

        returned[0]["metadata"]["title"] = "Also Modified"

        self.assertEqual(
            self.memory.get_candidate_products()[0]["metadata"]["title"],
            "Test Product"
        )

    def test_get_history_defensive_copy(self):
        self.memory.add_turn("Question", "Answer", self.products)

        history = self.memory.get_history()
        history[0]["products"][0]["metadata"]["title"] = "Modified"
        history[0]["user"] = "Modified question"

        stored = self.memory.get_history()

        self.assertEqual(stored[0]["user"], "Question")
        self.assertEqual(
            stored[0]["products"][0]["metadata"]["title"],
            "Test Product"
        )


if __name__ == "__main__":
    unittest.main()
