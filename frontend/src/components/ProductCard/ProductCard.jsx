import React from "react";
import "./ProductCard.css";

function ProductCard({ product }) {
  return (
    <div className="product-card">
      <div className="product-image">
        {product.image ? (
          <img src={product.image} alt={product.title} />
        ) : (
          <span className="product-placeholder">📦</span>
        )}
      </div>

      <div className="product-details">
        <h3>{product.title}</h3>

        {product.brand && (
          <p className="product-brand">{product.brand}</p>
        )}

        <div className="product-rating">
          <span>★</span>
          <strong>{product.rating ?? "N/A"}</strong>
          <span className="review-count">
            ({product.reviewCount ?? 0} reviews)
          </span>
        </div>

        <div className="product-price">
          {product.price != null ? `$${product.price}` : "Price unavailable"}
        </div>
      </div>
    </div>
  );
}

export default ProductCard;