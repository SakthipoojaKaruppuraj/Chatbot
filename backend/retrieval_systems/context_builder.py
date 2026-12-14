
class ContextBuilder:

    def build_context(self, products):

        if not products:
            return "No relevant products were found."

        context = []

        for rank, product in enumerate(products, start=1):

            # Support both flat and nested product records
            metadata = product.get("metadata") or {}
            data = {**metadata, **product}

            product_context = f"""
Product {rank}:

Product Name: {data.get('title', 'Unknown')}
Product ID: {data.get('parent_asin', 'Unknown')}
Category: {data.get('main_category', 'Unknown')}
Brand / Store: {data.get('store', 'Unknown')}
Average Product Rating: {data.get('average_rating', 'Unknown')}
Number of Ratings: {data.get('rating_number', 'Unknown')}
Price: {data.get('price', 'Not Available')}
Total Interactions: {data.get('total_interactions', 'Unknown')}
Unique Users: {data.get('unique_users', 'Unknown')}
Average Rating Given: {data.get('average_rating_given', 'Unknown')}
Rating Variability: {data.get('rating_variability', 'Unknown')}
Active Years: {data.get('active_years', 'Unknown')}
"""

            context.append(product_context.strip())

        return "\n\n".join(context)
