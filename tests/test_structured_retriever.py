import pandas as pd
import pytest

from backend.retrieval_systems.structured_retriever import StructuredRetriever


@pytest.fixture
def retriever(tmp_path):
    data = [
        {
            "parent_asin": "P001",
            "title": "ASUS VivoBook laptop Intel i5 8GB RAM SSD",
            "main_category": "Computers",
            "average_rating": 4.5,
            "price": 800,
            "store": "ASUS",
        },
        {
            "parent_asin": "P002",
            "title": "Dell Inspiron laptop Intel i7 16GB RAM SSD",
            "main_category": "Computers",
            "average_rating": 3.5,
            "price": 1200,
            "store": "Dell",
        },
        {
            "parent_asin": "P003",
            "title": "Sony Wireless Bluetooth Speakers",
            "main_category": "Electronics",
            "average_rating": 4.2,
            "price": 150,
            "store": "Sony",
        },
        {
            "parent_asin": "P004",
            "title": "Samsung Galaxy Smartphone",
            "main_category": "Cell Phones & Accessories",
            "average_rating": 4.8,
            "price": 600,
            "store": "Samsung",
        },
        {
            "parent_asin": "P005",
            "title": "Logitech Wireless Mouse",
            "main_category": "Computers",
            "average_rating": 3.0,
            "price": 25,
            "store": "Logitech",
        },
        {
            "parent_asin": "P006",
            "title": "Apple MacBook laptop M2 8GB RAM SSD",
            "main_category": "Computers",
            "average_rating": 4.0,
            "price": 999,
            "store": "Apple",
        },
    ]

    dataset_path = tmp_path / "test_products.csv"
    pd.DataFrame(data).to_csv(dataset_path, index=False)

    return StructuredRetriever(dataset_path=dataset_path)


def test_keyword_filter(retriever):
    result = retriever.filter_products(keyword="speaker")

    assert result["total_matches"] == 1
    assert result["products"][0]["parent_asin"] == "P003"


def test_brand_filter(retriever):
    result = retriever.filter_products(brand="ASUS")

    assert result["total_matches"] == 1
    assert result["products"][0]["store"] == "ASUS"


def test_category_filter(retriever):
    result = retriever.filter_products(category="Computers")

    assert result["total_matches"] == 4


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


def test_minimum_price(retriever):
    result = retriever.filter_products(min_price=600)

    assert result["total_matches"] == 4
    assert all(p["price"] >= 600 for p in result["products"])


def test_maximum_price(retriever):
    result = retriever.filter_products(max_price=600)

    assert result["total_matches"] == 3
    assert all(p["price"] <= 600 for p in result["products"])


def test_combined_filters(retriever):
    result = retriever.filter_products(
        category="Computers",
        brand="ASUS",
        min_rating=4.0,
        min_rating_inclusive=False,
        max_price=1000
    )

    assert result["total_matches"] == 1
    assert result["products"][0]["parent_asin"] == "P001"


def test_no_matching_products(retriever):
    result = retriever.filter_products(
        brand="NonExistentBrand"
    )

    assert result["total_matches"] == 0
    assert result["returned_count"] == 0
    assert result["products"] == []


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


def test_result_limit(retriever):
    result = retriever.filter_products(limit=2)

    assert result["total_matches"] == 6
    assert result["returned_count"] == 2
    assert len(result["products"]) == 2
