import pytest

from backend.memory.conversation_memory import ConversationMemory


@pytest.fixture
def memory():
    return ConversationMemory()


@pytest.fixture
def sample_products():
    return [
        {
            "metadata": {
                "parent_asin": "P001",
                "title": "ASUS VivoBook",
                "average_rating": "4.5",
                "price": "599.99"
            }
        }
    ]


def test_initial_memory_is_empty(memory):
    assert memory.get_memory_size() == 0
    assert memory.get_history() == []
    assert memory.get_latest_products() == []


def test_add_conversation_turn(memory):
    memory.add_turn("Find laptops", "Here are some laptops.")

    history = memory.get_history()

    assert len(history) == 1
    assert history[0]["user"] == "Find laptops"
    assert history[0]["assistant"] == "Here are some laptops."
    assert history[0]["products"] == []


def test_add_turn_with_products(memory, sample_products):
    memory.add_turn(
        "Find ASUS laptops",
        "Here are ASUS laptops.",
        products=sample_products
    )

    assert memory.get_latest_products() == sample_products


def test_formatted_history(memory):
    memory.add_turn("Find laptops", "Here are laptops.")
    memory.add_turn("Find speakers", "Here are speakers.")

    formatted = memory.get_formatted_history()

    assert "User: Find laptops" in formatted
    assert "Assistant: Here are laptops." in formatted
    assert "User: Find speakers" in formatted
    assert "Assistant: Here are speakers." in formatted


def test_empty_formatted_history(memory):
    assert memory.get_formatted_history() == "No previous conversation."


def test_max_turns_limit():
    memory = ConversationMemory(max_turns=3)

    for i in range(5):
        memory.add_turn(f"Question {i}", f"Answer {i}")

    history = memory.get_history()

    assert len(history) == 3
    assert history[0]["user"] == "Question 2"
    assert history[-1]["user"] == "Question 4"


def test_latest_products_are_retained(memory, sample_products):
    memory.add_turn(
        "Find ASUS laptops",
        "Found ASUS laptops.",
        products=sample_products
    )

    memory.add_turn(
        "Show only those rated above 4",
        "Two products match."
    )

    assert memory.get_latest_products() == sample_products


def test_latest_nonempty_products_are_returned(memory, sample_products):
    newer_products = [
        {
            "metadata": {
                "parent_asin": "P002",
                "title": "Dell Inspiron"
            }
        }
    ]

    memory.add_turn("First search", "First response", products=sample_products)
    memory.add_turn("Second search", "Second response", products=newer_products)

    assert memory.get_latest_products() == newer_products


def test_clear_memory(memory, sample_products):
    memory.add_turn(
        "Find laptops",
        "Here are laptops.",
        products=sample_products
    )

    memory.clear_memory()

    assert memory.get_memory_size() == 0
    assert memory.get_history() == []
    assert memory.get_latest_products() == []


def test_memory_size(memory):
    memory.add_turn("Question 1", "Answer 1")
    memory.add_turn("Question 2", "Answer 2")

    assert memory.get_memory_size() == 2


def test_products_default_to_empty_list(memory):
    memory.add_turn("Find laptops", "Here are laptops.")

    assert memory.get_history()[0]["products"] == []
