import React from "react";
import "./WelcomeSection.css";

function WelcomeSection({ onSuggestionClick }) {
  const suggestions = [
    {
      icon: "🔍",
      title: "Find Top-Rated Products",
      description: "Discover products with the best customer ratings.",
      prompt: "Suggest some top-rated products."
    },
    {
      icon: "⚖️",
      title: "Compare Products",
      description: "Compare products based on ratings and reviews.",
      prompt: "Help me compare some products."
    },
    {
      icon: "📊",
      title: "Analyze Customer Reviews",
      description: "Understand customer opinions and product insights.",
      prompt: "Analyze customer reviews for a product."
    }
  ];

  return (
    <section className="welcome-section">
      <div className="welcome-icon">✦</div>

      <h1>
        Hello! I'm <span>SAGO</span>
      </h1>

      <p className="welcome-description">
        Your intelligent shopping companion. Discover products,
        compare ratings, and make smarter purchasing decisions.
      </p>

      <div className="suggestion-grid">
        {suggestions.map((suggestion, index) => (
          <button
            className="suggestion-card"
            key={index}
            onClick={() => onSuggestionClick(suggestion.prompt)}
          >
            <span className="suggestion-icon">{suggestion.icon}</span>
            <h3>{suggestion.title}</h3>
            <p>{suggestion.description}</p>
          </button>
        ))}
      </div>
    </section>
  );
}

export default WelcomeSection;