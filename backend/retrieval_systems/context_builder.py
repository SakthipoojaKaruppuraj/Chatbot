
class ContextBuilder:

    def build_context(self, products):

        if not products:
            return "No relevant products were found."

        context = []

        for rank, product in enumerate(products, start=1):

            metadata = product.get("metadata", {})

            product_context = f"""
Product {rank}:

Product Name: {metadata.get('title', 'Unknown')}
Product ID: {metadata.get('parent_asin', 'Unknown')}
Category: {metadata.get('main_category', 'Unknown')}
Brand / Store: {metadata.get('store', 'Unknown')}
Average Product Rating: {metadata.get('average_rating', 'Unknown')}
Number of Ratings: {metadata.get('rating_number', 'Unknown')}
Price: {metadata.get('price', 'Not Available')}
Total Interactions: {metadata.get('total_interactions', 'Unknown')}
Unique Users: {metadata.get('unique_users', 'Unknown')}
Average Rating Given: {metadata.get('average_rating_given', 'Unknown')}
Rating Variability: {metadata.get('rating_variability', 'Unknown')}
Active Years: {metadata.get('active_years', 'Unknown')}
"""

            context.append(product_context.strip())

        final_context = "\n\n".join(context)

        return final_context


if __name__ == "__main__":

    # Sample retrieved product records for testing

    sample_products = [
        {
            "metadata": {
                "parent_asin": "B01LZV6TYQ",
                "title": "OontZ Angle 3 Plus Bluetooth Speaker",
                "main_category": "All Electronics",
                "store": "Cambridge Soundworks",
                "average_rating": "4.5",
                "rating_number": "8319",
                "price": "29.99",
                "total_interactions": "2084",
                "unique_users": "2084",
                "average_rating_given": "4.45",
                "rating_variability": "1.03",
                "active_years": "7"
            }
        }
    ]

    builder = ContextBuilder()

    context = builder.build_context(sample_products)

    print("\nPrepared LLM Context:\n")
    print(context)
