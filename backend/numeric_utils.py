import math

_CURRENCY_SYMBOLS = ("$", "₹", "€", "£", ",")


def parse_price_value(value):
    """
    Parse a price field into a finite non-negative float, supporting common
    currency symbols and thousands separators while rejecting booleans,
    negatives, and non-finite numbers. Returns None when invalid.
    """
    if isinstance(value, bool) or value is None:
        return None

    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        for token in _CURRENCY_SYMBOLS:
            text = text.replace(token, "")
        text = text.strip()
        if not text:
            return None
        try:
            number = float(text)
        except (TypeError, ValueError, OverflowError):
            return None

    if not math.isfinite(number) or number < 0:
        return None

    return number
