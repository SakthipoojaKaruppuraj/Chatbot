import pandas as pd
import pytest

from backend.retrieval_systems.structured_retriever import StructuredRetriever


@pytest.fixture
def retriever(tmp_path):
    data = [
        {
            "parent_asin": "P001",
            "title": "ASUS VivoBook",
            "main_category": "Computers",
            "average_rating": 4.5,
            "rating_number": 100,
            "price": 800,
            "store": "ASUS",
            "categories": "Computers/Laptops",
            "total_interactions": 100,
            "unique_users": 50,
            "average_rating_given": 4.2,
            "rating_variability": 0.5,
            "active_years": 2,
            "first_interaction": "2023-01-01",
            "latest_interaction": "2025-01-01",
        },
        {
            "parent_asin": "P002",
            "title": "Dell Inspiron",
            "main_category": "Computers",
            "average_rating": 3.5,
            "rating_number": 200,
            "price": 1200,
            "store": "Dell",
            "categories": "Computers/Laptops",
            "total_interactions": 200,
            "unique_users": 100,
            "average_rating_given": 3.8,
            "rating_variability": 0.7,
            "active_years": 3,
            "first_interaction": "2022-01-01",
            "latest_interaction": "2025-01-01",
        },
        {
            "parent_asin": "P003",
            "title": "Sony Bluetooth Speaker",
            "main_category": "Electronics",
            "average_rating": 4.2,
            "rating_number": 150,
            "price": 150,
            "store": "Sony",
            "categories": "Electronics/Audio/Speakers",
            "total_interactions": 150,
            "unique_users": 75,
            "average_rating_given": 4.1,
            "rating_variability": 0.4,
            "active_years": 2,
            "first_interaction": "2023-01-01",
            "latest_interaction": "2025-01-01",
        },
        {
            "parent_asin": "P004",
            "title": "Samsung Galaxy",
            "main_category": "Cell Phones",
            "average_rating": 4.8,
            "rating_number": 300,
            "price": 600,
            "store": "Samsung",
            "categories": "Electronics/Phones",
            "total_interactions": 300,
            "unique_users": 150,
            "average_rating_given": 4.7,
            "rating_variability": 0.3,
            "active_years": 4,
            "first_interaction": "2021-01-01",
            "latest_interaction": "2025-01-01",
        },
        {
            "parent_asin": "P005",
            "title": "Logitech Mouse",
            "main_category": "Computers",
            "average_rating": 3.0,
            "rating_number": 80,
            "price": 25,
            "store": "Logitech",
            "categories": "Computers/Accessories",
            "total_interactions": 80,
            "unique_users": 40,
            "average_rating_given": 3.2,
            "rating_variability": 0.8,
            "active_years": 1,
            "first_interaction": "2024-01-01",
            "latest_interaction": "2025-01-01",
        },
        {
            "parent_asin": "P006",
            "title": "Apple MacBook",
            "main_category": "Computers",
            "average_rating": 4.0,
            "rating_number": 250,
            "price": 999,
            "store": "Apple",
            "categories": "Computers/Laptops",
            "total_interactions": 250,
            "unique_users": 125,
            "average_rating_given": 4.3,
            "rating_variability": 0.4,
            "active_years": 3,
            "first_interaction": "2022-01-01",
            "latest_interaction": "2025-01-01",
        },
    ]

    dataset_path = tmp_path / "test_products.csv"
    pd.DataFrame(data).to_csv(dataset_path, index=False)

    return StructuredRetriever(dataset_path=dataset_path)


# Numerical rating filtering

def test_minimum_rating_exclusive(retriever):
    result = retriever.filter_products(
        min_rating=4.0,
        min_rating_inclusive=False
    )

    assert result["total_matches"] == 3
    assert all(p["average_rating"] > 4.0 for p in result["products"])


def test_minimum_rating_inclusive(retriever):
    result = retriever.filter_products(
        min_rating=4.0,
        min_rating_inclusive=True
    )

    assert result["total_matches"] == 4
    assert all(p["average_rating"] >= 4.0 for p in result["products"])


def test_maximum_rating_exclusive(retriever):
    result = retriever.filter_products(
        max_rating=4.0,
        max_rating_inclusive=False
    )

    assert result["total_matches"] == 2
    assert all(p["average_rating"] < 4.0 for p in result["products"])


def test_maximum_rating_inclusive(retriever):
    result = retriever.filter_products(
        max_rating=4.0,
        max_rating_inclusive=True
    )

    assert result["total_matches"] == 3
    assert all(p["average_rating"] <= 4.0 for p in result["products"])


# Numerical price filtering

def test_minimum_price(retriever):
    result = retriever.filter_products(min_price=600)

    assert result["total_matches"] == 4
    assert all(p["price"] >= 600 for p in result["products"])


def test_maximum_price(retriever):
    result = retriever.filter_products(max_price=600)

    assert result["total_matches"] == 3
    assert all(p["price"] <= 600 for p in result["products"])


def test_price_range(retriever):
    result = retriever.filter_products(
        min_price=500,
        max_price=1000
    )

    assert result["total_matches"] == 3
    assert all(500 <= p["price"] <= 1000 for p in result["products"])


def test_combined_numerical_filters(retriever):
    result = retriever.filter_products(
        min_rating=4.0,
        min_rating_inclusive=False,
        max_price=1000
    )

    assert result["total_matches"] == 3
    assert all(
        p["average_rating"] > 4.0 and p["price"] <= 1000
        for p in result["products"]
    )


# Gemini-selected category paths

def test_category_path_filter(retriever):
    result = retriever.filter_products(
        category_paths=["Computers/Laptops"]
    )

    assert result["total_matches"] == 3
    assert {
        p["parent_asin"] for p in result["products"]
    } == {"P001", "P002", "P006"}


# FAISS-retrieved or previous product IDs

def test_product_ids_filter(retriever):
    result = retriever.filter_products(
        product_ids=["P001", "P003"]
    )

    assert result["total_matches"] == 2
    assert {
        p["parent_asin"] for p in result["products"]
    } == {"P001", "P003"}


def test_product_ids_with_rating_filter(retriever):
    result = retriever.filter_products(
        product_ids=["P001", "P002", "P006"],
        min_rating=4.0,
        min_rating_inclusive=False
    )

    assert result["total_matches"] == 1
    assert result["products"][0]["parent_asin"] == "P001"


def test_category_path_and_price_filter(retriever):
    result = retriever.filter_products(
        category_paths=["Computers/Laptops"],
        max_price=1000
    )

    assert result["total_matches"] == 2


# Result handling

def test_no_matching_products(retriever):
    result = retriever.filter_products(
        product_ids=["UNKNOWN"]
    )

    assert result["total_matches"] == 0
    assert result["returned_count"] == 0
    assert result["products"] == []


def test_result_limit(retriever):
    result = retriever.filter_products(limit=2)

    assert result["total_matches"] == 6
    assert result["returned_count"] == 2
    assert len(result["products"]) == 2


def test_zero_result_limit(retriever):
    result = retriever.filter_products(limit=0)

    assert result["total_matches"] == 6
    assert result["returned_count"] == 0
    assert result["products"] == []


# Input validation

@pytest.mark.parametrize("value", [-1, 6, float("inf"), float("nan"), True])
def test_invalid_rating_rejected(retriever, value):
    with pytest.raises((ValueError, TypeError)):
        retriever.filter_products(min_rating=value)


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan"), True])
def test_invalid_price_rejected(retriever, value):
    with pytest.raises((ValueError, TypeError)):
        retriever.filter_products(min_price=value)


def test_minimum_rating_greater_than_maximum_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.filter_products(
            min_rating=4.5,
            max_rating=3.0
        )


def test_minimum_price_greater_than_maximum_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.filter_products(
            min_price=1000,
            max_price=500
        )


def test_invalid_product_ids_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.filter_products(product_ids=["P001", ""])


def test_invalid_category_paths_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.filter_products(category_paths=[""])


def test_invalid_limit_rejected(retriever):
    with pytest.raises((ValueError, TypeError)):
        retriever.filter_products(limit=-1)


def test_non_integer_limit_rejected(retriever):
    with pytest.raises(TypeError):
        retriever.filter_products(limit=2.5)
