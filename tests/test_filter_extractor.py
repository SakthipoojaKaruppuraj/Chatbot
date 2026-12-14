import pytest

from backend.retrieval_systems.filter_extractor import FilterExtractor


@pytest.fixture
def extractor():
    return FilterExtractor()


def test_basic_keyword(extractor):
    result = extractor.extract_filters("Find laptops")
    assert result["keyword"] == "laptops"


def test_brand_extraction(extractor):
    result = extractor.extract_filters("Find ASUS laptops")
    assert result["brand"] == "asus"
    assert result["keyword"] == "laptops"


def test_category_extraction(extractor):
    result = extractor.extract_filters("Find laptops in Computers")
    assert result["category"] == "computers"
    assert result["keyword"] == "laptops"


def test_minimum_rating_exclusive(extractor):
    result = extractor.extract_filters("Find laptops rated above 4")
    assert result["min_rating"] == 4.0
    assert result["min_rating_inclusive"] is False


def test_minimum_rating_inclusive(extractor):
    result = extractor.extract_filters("Find laptops rated at least 4")
    assert result["min_rating"] == 4.0
    assert result["min_rating_inclusive"] is True


def test_maximum_rating_exclusive(extractor):
    result = extractor.extract_filters("Find laptops rated below 3.5")
    assert result["max_rating"] == 3.5
    assert result["max_rating_inclusive"] is False


def test_maximum_rating_inclusive(extractor):
    result = extractor.extract_filters("Find laptops rated at most 3.5")
    assert result["max_rating"] == 3.5
    assert result["max_rating_inclusive"] is True


def test_maximum_price(extractor):
    result = extractor.extract_filters("Find laptops below $1000")
    assert result["max_price"] == 1000.0


def test_minimum_price(extractor):
    result = extractor.extract_filters("Find laptops above $500")
    assert result["min_price"] == 500.0


def test_price_range(extractor):
    result = extractor.extract_filters(
        "Find laptops between $500 and $1000"
    )
    assert result["min_price"] == 500.0
    assert result["max_price"] == 1000.0


def test_combined_filters(extractor):
    result = extractor.extract_filters(
        "Find ASUS laptops in Computers rated above 4 and below $1000"
    )

    assert result["keyword"] == "laptops"
    assert result["brand"] == "asus"
    assert result["category"] == "computers"
    assert result["min_rating"] == 4.0
    assert result["min_rating_inclusive"] is False
    assert result["max_price"] == 1000.0


def test_follow_up_rating_filter(extractor):
    result = extractor.extract_filters(
        "Show only those rated above 4"
    )

    assert result["keyword"] is None
    assert result["min_rating"] == 4.0
    assert result["min_rating_inclusive"] is False


def test_default_filters(extractor):
    result = extractor.extract_filters("Find laptops")

    assert result["max_rating"] is None
    assert result["min_rating"] is None
    assert result["min_price"] is None
    assert result["max_price"] is None
    assert result["min_rating_inclusive"] is True
    assert result["max_rating_inclusive"] is True
