
import json
import re
import math

from backend.llm.llm_client import generate_response


class AnswerabilityValidator:

    ATTRIBUTE_FIELD_MAP = {
        "price": ["price"],
        "cost": ["price"],
        "rating": ["average_rating", "average_rating_given"],
        "average rating": ["average_rating", "average_rating_given"],
        "brand": ["brand", "store"],
        "store": ["store", "brand"],
        "category": ["main_category", "categories"],
        "product category": ["main_category", "categories"],
        "review count": ["rating_number", "review_count", "reviews"],
        "number of reviews": ["rating_number", "review_count", "reviews"],
        "popularity": ["total_interactions", "rating_number"],
        "storage": ["storage", "storage_capacity", "capacity"],
        "memory": ["memory", "ram", "memory_size"],
        "ram": ["ram", "memory"],
        "weight": ["weight", "item_weight", "product_weight"],
        "dimensions": ["dimensions", "product_dimensions", "item_dimensions"],
        "power": ["power", "wattage", "output_power"],
        "battery capacity": ["battery_capacity", "battery"],
        "connectivity": ["connectivity", "wireless_technology"],
        "screen size": ["screen_size", "display_size"],
        "battery life": ["battery_life", "playtime", "battery_duration"],
        "display size": ["display_size", "screen_size"]
    }

    # --------------------------------------------------
    # REQUIREMENT EXTRACTION
    # --------------------------------------------------

    def extract_requirements(self, user_query):

        prompt = f"""
You are a strict product attribute extraction component.

Analyze the user's query and identify ONLY product attributes
whose information or values the user explicitly requests.

USER QUERY:
{user_query}

Return ONLY valid JSON in this structure:

{{
    "requested_attributes": [
        {{
            "attribute": "price",
            "evidence_terms": ["price", "cost"],
            "condition": {{
                "operator": "<",
                "value": 50,
                "unit": "currency"
            }}
        }}
    ]
}}

Rules:
1. Extract only explicitly requested attributes.
2. Product names and categories alone are not attributes.
3. Do not infer specifications from product types.
4. Recognize price, rating, battery life, storage, RAM,
   weight, dimensions, power, waterproofing and other requested attributes.
5. Include alternative evidence terms.
6. Extract numerical conditions using >, <, >=, <=, or ==.
7. Use null when no numerical condition exists.
8. Do not invent attributes, values, or conditions.
9. Return an empty list when no attributes are requested.
10. Return valid JSON only.
11. For RAM, use unit GB or TB.
12. For storage, recognize SSD, HDD, NVMe and storage capacity.
13. Do not confuse graphics card memory with system RAM.
14. For waterproofing, recognize waterproof, water-resistant,
    splashproof and IP water-resistance ratings.
"""

        try:
            response = generate_response(prompt)

            if not response:
                return None

            response = re.sub(
                r"```(?:json)?|```",
                "",
                response
            ).strip()

            result = json.loads(response)

            if not isinstance(result, dict):
                return None

            attributes = result.get("requested_attributes")

            if not isinstance(attributes, list):
                return None

            valid_attributes = []

            for item in attributes:

                if not isinstance(item, dict):
                    continue

                attribute = item.get("attribute")

                if not isinstance(attribute, str) or not attribute.strip():
                    continue

                evidence = item.get("evidence_terms", [])

                if not isinstance(evidence, list):
                    evidence = []

                condition = item.get("condition")

                if not isinstance(condition, dict):
                    condition = None

                valid_attributes.append({
                    "attribute": attribute.strip(),
                    "evidence_terms": evidence,
                    "condition": condition
                })

            return {
                "requested_attributes": valid_attributes
            }

        except Exception as error:
            print(f"Requirement Extraction Error: {error}")
            return None

    # --------------------------------------------------
    # PRODUCT DATA EXTRACTION
    # --------------------------------------------------

    @staticmethod
    def _get_product_data(product):

        if not isinstance(product, dict):
            return {}

        metadata = product.get("metadata") or {}

        if not isinstance(metadata, dict):
            metadata = {}

        return {**metadata, **product}

    @staticmethod
    def _get_product_text(product):

        data = AnswerabilityValidator._get_product_data(product)

        searchable_fields = [
            "title",
            "text",
            "description",
            "specifications",
            "specs",
            "features",
            "product_description",
            "categories",
            "main_category"
        ]

        values = []

        for field in searchable_fields:

            value = data.get(field)

            if isinstance(value, str):
                values.append(value)

            elif isinstance(value, list):
                values.extend(str(item) for item in value)

            elif isinstance(value, dict):
                values.extend(
                    f"{key} {item}"
                    for key, item in value.items()
                )

        return " ".join(values).lower()

    @staticmethod
    def _normalize_attribute(attribute):

        return re.sub(
            r"[_\-]+",
            " ",
            str(attribute).lower().strip()
        )

    @staticmethod
    def _has_value(value):

        if value is None:
            return False

        if isinstance(value, str):
            return bool(value.strip())

        if isinstance(value, (list, dict)):
            return bool(value)

        return True

    # --------------------------------------------------
    # WATERPROOF DETECTION
    # --------------------------------------------------

    
    @staticmethod
    def _resolve_waterproof(product):
        """
        Detect explicit waterproof evidence from product title and text.
        Exclude accessory products such as cases, covers and chargers.
        """

        data = AnswerabilityValidator._get_product_data(product)

        title = str(data.get("title") or "").lower()
        product_text = AnswerabilityValidator._get_product_text(product)

        # Check accessories first so that a waterproof speaker mentioned
        # in an accessory title is not treated as a waterproof speaker.
        accessory_patterns = [
            r"\bcase\b",
            r"\bpouch\b",
            r"\bsleeve\b",
            r"\bcover\b",
            r"\bcarrying\s+bag\b",
            r"\bcharger\b",
            r"\badapter\b",
            r"\bpower\s+supply\b",
            r"\breplacement\b"
        ]

        if any(
            re.search(pattern, title, re.IGNORECASE)
            for pattern in accessory_patterns
        ):
            return {
                "available": False,
                "value": None,
                "source": None
            }

        waterproof_patterns = [
            r"\bwaterproof\b",
            r"\bwater[\s-]+proof\b",
            r"\bwater[\s-]+resistant\b",
            r"\bwater-resistant\b",
            r"\bsplashproof\b",
            r"\bsplash[\s-]+proof\b",
            r"\bsplash[\s-]+resistant\b",
            r"\bwater[\s-]+repellent\b",
            r"\bwater[\s-]+tight\b",
            r"\bipx[4-8]\b",
            r"\bip[0-6][4-8]\b"
        ]

        for pattern in waterproof_patterns:
            if re.search(pattern, product_text, re.IGNORECASE):
                return {
                    "available": True,
                    "value": True,
                    "source": "waterproof_text"
                }

        return {
            "available": False,
            "value": None,
            "source": None
        }

    # --------------------------------------------------
    # CAPACITY EXTRACTION
    # --------------------------------------------------

    @staticmethod
    def _capacity_to_gb(value, unit):
        """
        Convert capacity to MB, matching _convert_to_base().
        """

        value = float(value)
        unit = unit.lower()

        if unit == "tb":
            return value * (1024 ** 2)

        if unit == "gb":
            return value * 1024

        if unit == "mb":
            return value

        return None

    @staticmethod
    def _extract_capacity_matches(text, attribute):
        """
        Extract RAM and storage capacities independently.
        """

        text = str(text).lower()
        attribute = AnswerabilityValidator._normalize_attribute(attribute)

        matches = []

        capacity_pattern = (
            r"(?<![\w.])"
            r"(\d+(?:\.\d+)?)\s*(tb|gb|mb)\b"
        )

        clauses = re.split(r"[,;\n|]+|\s+\+\s+", text)

        for clause in clauses:

            for match in re.finditer(capacity_pattern, clause):

                number, unit = match.groups()

                if attribute in {"ram", "memory"}:

                    if re.search(
                        r"\b(gddr\d*|vram|video memory|graphics memory|gpu)\b",
                        clause
                    ):
                        continue

                    if not re.search(
                        r"\b(ram|system memory|ddr[3-5])\b",
                        clause
                    ):
                        continue

                    if re.search(
                        r"\b(ssd|hdd|nvme|storage|hard drive)\b",
                        clause
                    ):
                        continue

                elif attribute == "storage":

                    if not re.search(
                        r"\b(ssd|hdd|nvme|storage|hard drive)\b",
                        clause
                    ):
                        continue

                else:
                    continue

                converted = AnswerabilityValidator._capacity_to_gb(
                    number,
                    unit
                )

                if converted is not None:
                    matches.append(converted)

        return matches
    
    
    @staticmethod
    def _extract_battery_life_values(text):
        """
        Extract explicit battery-life/playtime values.
        Returns values in minutes.
        """

        text = str(text).lower()

        pattern = (
            r"(?<![\w.])"
            r"(\d+(?:\.\d+)?)"
            r"\s*(?:hours?|hrs?|hr|h)\b"
        )

        matches = re.findall(pattern, text, re.IGNORECASE)

        values = []

        for match in matches:
            try:
                minutes = float(match) * 60

                if minutes not in values:
                    values.append(minutes)

            except (TypeError, ValueError):
                continue

        return values

    # --------------------------------------------------
    # GENERIC ATTRIBUTE RESOLVER
    # --------------------------------------------------

    def _resolve_attribute(self, attribute, evidence_terms, product):

        data = self._get_product_data(product)

        normalized_attribute = self._normalize_attribute(attribute)

        product_text = self._get_product_text(product)

        # WATERPROOF
        if normalized_attribute in {
            "waterproof",
            "water resistance",
            "water resistant",
            "waterproofing"
        }:
            return self._resolve_waterproof(product)

        # RAM AND STORAGE
        if normalized_attribute in {"ram", "memory", "storage"}:

            capacity_values = self._extract_capacity_matches(
                product_text,
                normalized_attribute
            )

            if capacity_values:
                return {
                    "available": True,
                    "value": capacity_values,
                    "numeric_value": None,
                    "numeric_values": capacity_values,
                    "source": "capacity_text"
                }

            return {
                "available": False,
                "value": None,
                "numeric_value": None,
                "numeric_values": [],
                "source": None
            }

        # BATTERY LIFE
        if normalized_attribute == "battery life":

            battery_text = product_text

            for field in [
                "battery_life",
                "playtime",
                "battery_duration"
            ]:
                value = data.get(field)

                if value is not None:
                    battery_text += " " + str(value).lower()

            battery_values = self._extract_battery_life_values(
                battery_text
            )

            if battery_values:
                return {
                    "available": True,
                    "value": battery_values,
                    "numeric_value": battery_values[0],
                    "numeric_values": battery_values,
                    "source": "battery_text"
                }

            return {
                "available": False,
                "value": None,
                "numeric_value": None,
                "numeric_values": [],
                "source": None
            }

        # OTHER STRUCTURED ATTRIBUTES
        field_candidates = self.ATTRIBUTE_FIELD_MAP.get(
            normalized_attribute,
            []
        )

        for field in field_candidates:

            value = data.get(field)

            if self._has_value(value):

                numeric_value = None

                if not isinstance(value, (list, dict)):

                    try:
                        if isinstance(value, str):

                            match = re.search(
                                r"-?\d+(?:,\d{3})*(?:\.\d+)?",
                                value
                            )

                            if match:
                                numeric_value = float(
                                    match.group().replace(",", "")
                                )

                        else:
                            numeric_value = float(value)

                    except (TypeError, ValueError):
                        numeric_value = None

                return {
                    "available": True,
                    "value": value,
                    "numeric_value": numeric_value,
                    "numeric_values": (
                        [numeric_value]
                        if numeric_value is not None
                        else []
                    ),
                    "source": field
                }

        terms = [
            str(term).lower().strip()
            for term in evidence_terms
            if term
        ]

        if normalized_attribute:
            terms.append(normalized_attribute)

        terms = list(set(terms))

        if any(term in product_text for term in terms):
            return {
                "available": True,
                "value": None,
                "numeric_value": None,
                "numeric_values": [],
                "source": "product_text"
            }

        return {
            "available": False,
            "value": None,
            "numeric_value": None,
            "numeric_values": [],
            "source": None
        }
    # --------------------------------------------------
    # UNIT NORMALIZATION
    # --------------------------------------------------

    @staticmethod
    def _normalize_unit(unit):

        aliases = {
            "hour": "hours", "hours": "hours",
            "hr": "hours", "hrs": "hours", "h": "hours",

            "minute": "minutes", "minutes": "minutes",
            "min": "minutes", "mins": "minutes",

            "gb": "gb", "gigabyte": "gb", "gigabytes": "gb",
            "tb": "tb", "terabyte": "tb", "terabytes": "tb",
            "mb": "mb", "megabyte": "mb", "megabytes": "mb",

            "w": "watts", "watt": "watts", "watts": "watts",
            "kw": "kilowatts", "kilowatt": "kilowatts",
            "kilowatts": "kilowatts",

            "mah": "mah", "milliamp hours": "mah",
            "milliamp-hours": "mah",

            "ah": "ah", "amp hours": "ah", "amp-hours": "ah",

            "g": "grams", "gram": "grams", "grams": "grams",
            "kg": "kilograms", "kilogram": "kilograms",
            "kilograms": "kilograms",
            "mg": "milligrams", "milligram": "milligrams",
            "milligrams": "milligrams",

            "mm": "mm", "millimeter": "mm",
            "millimeters": "mm", "millimetre": "mm",
            "millimetres": "mm",

            "cm": "cm", "centimeter": "cm",
            "centimeters": "cm", "centimetre": "cm",
            "centimetres": "cm",

            "m": "meters", "meter": "meters", "meters": "meters",
            "metre": "meters", "metres": "meters",

            "in": "inches", "inch": "inches", "inches": "inches",
            "ft": "feet", "foot": "feet", "feet": "feet",

            "%": "percent", "percent": "percent",
            "v": "volts", "volt": "volts", "volts": "volts",

            "currency": "currency", "dollar": "currency",
            "dollars": "currency", "usd": "currency"
        }

        if unit is None:
            return None

        return aliases.get(str(unit).lower().strip())

    @staticmethod
    def _convert_to_base(value, unit):

        unit = AnswerabilityValidator._normalize_unit(unit)

        conversions = {
            "hours": ("time", 60),
            "minutes": ("time", 1),

            "mb": ("storage", 1),
            "gb": ("storage", 1024),
            "tb": ("storage", 1024 ** 2),

            "watts": ("power", 1),
            "kilowatts": ("power", 1000),

            "mah": ("capacity", 1),
            "ah": ("capacity", 1000),

            "grams": ("weight", 1),
            "kilograms": ("weight", 1000),
            "milligrams": ("weight", 0.001),

            "mm": ("length", 1),
            "cm": ("length", 10),
            "meters": ("length", 1000),
            "inches": ("length", 25.4),
            "feet": ("length", 304.8),

            "percent": ("percentage", 1),
            "volts": ("voltage", 1),
            "currency": ("currency", 1)
        }

        if unit not in conversions:
            return None

        return float(value) * conversions[unit][1]

    # --------------------------------------------------
    # NUMERIC EXTRACTION
    # --------------------------------------------------

    @staticmethod
    def _extract_numeric_values(text, unit):

        normalized_unit = AnswerabilityValidator._normalize_unit(unit)

        if not normalized_unit:
            return []

        unit_patterns = {
            "hours": r"hours?|hrs?|hr|h",
            "minutes": r"minutes?|mins?|min",
            "gb": r"gigabytes?|gb",
            "tb": r"terabytes?|tb",
            "mb": r"megabytes?|mb",
            "watts": r"watts?|w",
            "kilowatts": r"kilowatts?|kw",
            "mah": r"mah|milliamp(?:ere)?[- ]?hours?",
            "ah": r"ah|amp(?:ere)?[- ]?hours?",
            "grams": r"grams?|g",
            "kilograms": r"kilograms?|kg",
            "milligrams": r"milligrams?|mg",
            "mm": r"millimeters?|millimetres?|mm",
            "cm": r"centimeters?|centimetres?|cm",
            "meters": r"meters?|metres?|m",
            "inches": r"inches|inch|in\b",
            "feet": r"feet|foot|ft",
            "percent": r"%|percent",
            "volts": r"volts?|v",
            "currency": r"\$|usd|dollars?"
        }

        families = {
            "hours": "time", "minutes": "time",
            "gb": "storage", "tb": "storage", "mb": "storage",
            "watts": "power", "kilowatts": "power",
            "mah": "capacity", "ah": "capacity",
            "grams": "weight", "kilograms": "weight",
            "milligrams": "weight",
            "mm": "length", "cm": "length",
            "meters": "length", "inches": "length", "feet": "length",
            "percent": "percentage", "volts": "voltage",
            "currency": "currency"
        }

        requested_family = families.get(normalized_unit)

        if not requested_family:
            return []

        values = []

        for actual_unit, unit_pattern in unit_patterns.items():

            if families.get(actual_unit) != requested_family:
                continue

            pattern = (
                rf"(?<![\w.])"
                rf"(\d+(?:,\d{{3}})*(?:\.\d+)?)"
                rf"\+?[\s-]*"
                rf"(?:{unit_pattern})"
                rf"(?![A-Za-z])"
            )

            matches = re.findall(
                pattern,
                str(text),
                flags=re.IGNORECASE
            )

            for match in matches:

                try:
                    number = float(match.replace(",", ""))

                    converted = AnswerabilityValidator._convert_to_base(
                        number,
                        actual_unit
                    )

                    if converted is not None:
                        values.append(converted)

                except (TypeError, ValueError):
                    continue

        return values

    # --------------------------------------------------
    # CONDITION EVALUATION
    # --------------------------------------------------

    @staticmethod
    def _evaluate_condition(values, condition):

        if not values or not isinstance(condition, dict):
            return "UNVERIFIABLE"

        operator = condition.get("operator")

        if operator == "=":
            operator = "=="

        if operator not in {">", "<", ">=", "<=", "=="}:
            return "UNVERIFIABLE"

        try:
            expected_value = float(condition.get("value"))
            numeric_values = [float(value) for value in values]

        except (TypeError, ValueError):
            return "UNVERIFIABLE"

        if not all(
            math.isfinite(value)
            for value in numeric_values + [expected_value]
        ):
            return "UNVERIFIABLE"

        unit = condition.get("unit")

        normalized_unit = AnswerabilityValidator._normalize_unit(unit)

        if normalized_unit:
            expected_value = AnswerabilityValidator._convert_to_base(
                expected_value,
                normalized_unit
            )

            if expected_value is None:
                return "UNVERIFIABLE"

        for value in numeric_values:

            if operator == ">" and value > expected_value:
                return "SATISFIED"

            elif operator == "<" and value < expected_value:
                return "SATISFIED"

            elif operator == ">=" and value >= expected_value:
                return "SATISFIED"

            elif operator == "<=" and value <= expected_value:
                return "SATISFIED"

            elif operator == "==" and value == expected_value:
                return "SATISFIED"

        return "NOT_SATISFIED"
    
    
    def validate_product_relevance(self, user_query, products):
        """
        Use Gemini to identify products that genuinely match
        the user's requested product type.
        """

        if not products:
            return {
                "status": "NO_PRODUCTS",
                "relevant_product_indices": [],
                "excluded_products": []
            }

        product_details = []

        for index, product in enumerate(products):

            data = self._get_product_data(product)

            product_details.append({
                "index": index,
                "title": str(data.get("title") or ""),
                "category": str(data.get("main_category") or ""),
                "store": str(data.get("store") or "")
            })

        prompt = f"""
You are a strict product relevance evaluator for a product
recommendation system.

USER REQUEST:
{user_query}

PRODUCT CANDIDATES:
{json.dumps(product_details, ensure_ascii=False)}

TASK:
Evaluate whether each candidate genuinely matches the
product type and intent expressed in the user's request.

CLASSIFICATION RULES:

1. Include products that directly match the requested product type.
2. Exclude accessories, replacement parts, and products that
   merely mention compatibility with the requested product.
3. Exclude products that are related but are actually a
   different product type.
4. Treat novelty products and unusual alternative uses as
   lower relevance. Exclude them when they do not represent
   a normal example of the requested product.
5. Do not exclude a genuine product merely because its brand
   is unfamiliar or its rating is low.
6. Do not use rating, popularity, or price to determine
   product-type relevance.
7. Evaluate the actual product represented by its title
   and category, not isolated matching words.
8. Preserve the original candidate indices.

Return ONLY valid JSON:

{{
    "relevant_product_indices": [0, 2, 4],
    "excluded_products": [
        {{
            "index": 1,
            "reason": "Novelty product rather than a conventional product."
        }}
    ]
}}

Include every candidate in either the relevant or excluded list.
Do not invent product indices.
"""

        try:

            response = generate_response(prompt)

            if not response:
                raise ValueError("Empty Gemini response.")

            response = re.sub(
                r"```(?:json)?|```",
                "",
                response
            ).strip()

            result = json.loads(response)

            if not isinstance(result, dict):
                raise ValueError("Invalid response structure.")

            relevant_indices = result.get(
                "relevant_product_indices"
            )

            if not isinstance(relevant_indices, list):
                raise ValueError("Missing relevant product indices.")

            relevant_indices = list(dict.fromkeys(
                index
                for index in relevant_indices
                if isinstance(index, int)
                and not isinstance(index, bool)
                and 0 <= index < len(products)
            ))

            excluded_products = result.get(
                "excluded_products", []
            )

            if not isinstance(excluded_products, list):
                excluded_products = []

            return {
                "status": "SUCCESS",
                "relevant_product_indices": relevant_indices,
                "excluded_products": excluded_products
            }

        except Exception as error:

            print(
                f"Product Relevance Validation Error: {error}"
            )

            # Fail open: do not discard products if Gemini fails.
            return {
                "status": "ERROR",
                "relevant_product_indices": list(
                    range(len(products))
                ),
                "excluded_products": []
            }


    # --------------------------------------------------
    # MANDATORY-CONDITION FILTERING
    # --------------------------------------------------

    def validate_answerability(self, user_query, products):

        empty_result = {
            "status": "NOT_ANSWERABLE",
            "reason": "No products were retrieved.",
            "requested_attributes": [],
            "available_attributes": [],
            "missing_attributes": [],
            "matching_products": [],
            "matching_product_indices": [],
            "non_matching_products": [],
            "unverifiable_products": [],
            "product_coverage": []
        }

        if not products:
            return empty_result

        requirements = self.extract_requirements(user_query)

        if requirements is None:
            return {
                **empty_result,
                "status": None,
                "reason": "Requirement extraction failed."
            }

        requested_attributes = requirements["requested_attributes"]

        if not requested_attributes:
            return {
                **empty_result,
                "status": "ANSWERABLE",
                "reason": "No specific attributes require validation.",
                "matching_products": 
                    [
                        self._get_product_data(product).get(
                            "title", "Unknown"
                        )
                        for product in products
                    ],
                "matching_product_indices": list(range(len(products)))
            }

        # Detect comparative questions.
        # Detect comparative and ranking questions.
        comparison_query = bool(
            re.search(
                r"\b(highest|lowest|longest|shortest|"
                r"most|least|maximum|minimum|best|worst|"
                r"cheapest|cheap|affordable|"
                r"top[- ]rated|highest[- ]rated|best[- ]rated|"
                r"most[- ]popular|most[- ]reviewed|"
                r"best[- ]selling|bestselling)\b",
                user_query,
                re.IGNORECASE
            )
        )

        product_coverage = []
        matching_products = []
        matching_product_indices = []
        non_matching_products = []
        unverifiable_products = []

        for product_index, product in enumerate(products):

            data = self._get_product_data(product)
            title = data.get("title") or "Unknown"

            available = []
            missing = []
            condition_results = {}
            extracted_values = {}

            for attribute_info in requested_attributes:

                attribute = attribute_info.get("attribute", "")

                evidence_terms = attribute_info.get(
                    "evidence_terms",
                    []
                )

                if not isinstance(evidence_terms, list):
                    evidence_terms = []

                resolved = self._resolve_attribute(
                    attribute,
                    evidence_terms,
                    product
                )

                normalized_attribute = self._normalize_attribute(
                    attribute
                )

                numeric_values = resolved.get(
                    "numeric_values", []
                )

                extracted_values[attribute] = numeric_values

                # Missing information is recorded, not invented.
                if not resolved["available"]:

                    missing.append(attribute)
                    condition_results[attribute] = "MISSING"
                    continue

                available.append(attribute)

                condition = attribute_info.get("condition")

                # Comparative questions should not be treated as
                # numerical mandatory-condition filters.
                if comparison_query:
                    condition_results[attribute] = "AVAILABLE"
                    continue

                if condition is None:
                    condition_results[attribute] = "AVAILABLE"
                    continue

                # Boolean waterproofing.
                if normalized_attribute in {
                    "waterproof",
                    "water resistance",
                    "water resistant",
                    "waterproofing"
                }:

                    if resolved.get("value") is True:
                        condition_results[attribute] = "SATISFIED"
                    else:
                        condition_results[attribute] = "NOT_SATISFIED"

                    continue

                if not isinstance(condition, dict):
                    condition_results[attribute] = "UNVERIFIABLE"
                    continue

                if numeric_values:
                    values = numeric_values

                elif resolved.get("numeric_value") is not None:
                    values = [resolved["numeric_value"]]

                else:
                    if normalized_attribute in {
                        "ram", "memory", "storage",
                        "battery life",
                        "waterproof", "water resistance",
                        "water resistant", "waterproofing"
                    }:
                        values = []

                    else:
                        values = self._extract_numeric_values(
                            self._get_product_text(product),
                            condition.get("unit")
                        )

                result = self._evaluate_condition(
                    values,
                    condition
                )

                condition_results[attribute] = result

            product_result = {
                "product_index": product_index,
                "product": title,
                "available_attributes": available,
                "missing_attributes": missing,
                "condition_results": condition_results,
                "extracted_values": extracted_values
            }

            product_coverage.append(product_result)

            results = list(condition_results.values())

            # Comparison: retain all previously retrieved products.
            # The LLM can compare known values and report unknown values.
            if comparison_query:

                matching_products.append(title)
                matching_product_indices.append(product_index)

                continue

            if results and all(
                result in {"AVAILABLE", "SATISFIED"}
                for result in results
            ):

                matching_products.append(title)
                matching_product_indices.append(product_index)

            elif any(
                result in {"UNVERIFIABLE", "MISSING"}
                for result in results
            ):

                unverifiable_products.append(title)

            elif any(
                result == "NOT_SATISFIED"
                for result in results
            ):

                non_matching_products.append(title)

        available_attributes = []
        missing_attributes = []

        for attribute_info in requested_attributes:

            attribute = attribute_info.get("attribute", "")

            if any(
                attribute in item["available_attributes"]
                for item in product_coverage
            ):
                available_attributes.append(attribute)

            else:
                missing_attributes.append(attribute)

        has_unverified = bool(unverifiable_products)

        has_missing_product_data = any(
            item["missing_attributes"]
            for item in product_coverage
        )

        if not available_attributes:
            status = "NOT_ANSWERABLE"

        elif (
            missing_attributes
            or has_missing_product_data
            or has_unverified
        ):
            status = "PARTIALLY_ANSWERABLE"

        else:
            status = "ANSWERABLE"

        return {
            "status": status,
            "reason": (
                "Comparative query: products retained for comparison."
                if comparison_query
                else "All mandatory conditions were evaluated."
            ),
            "is_comparison_query": comparison_query,
            "has_numerical_conditions": any(
                isinstance(item.get("condition"), dict)
                for item in requested_attributes
            ),
            "requested_attributes": [
                item.get("attribute")
                for item in requested_attributes
            ],
            "available_attributes": available_attributes,
            "missing_attributes": missing_attributes,
            "matching_products": matching_products,
            "matching_product_indices": matching_product_indices,
            "non_matching_products": non_matching_products,
            "unverifiable_products": unverifiable_products,
            "product_coverage": product_coverage
        }
        
    