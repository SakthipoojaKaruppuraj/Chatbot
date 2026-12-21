
import React, { useEffect, useRef } from "react";
import Message from "../Message/Message";
import ProductCard from "../ProductCard/ProductCard";
import "./ChatWindow.css";

function ChatWindow({ messages, isLoading }) {
  const messagesEndRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({
      behavior: "smooth"
    });
  }, [messages, isLoading]);

  return (
    <div className="chat-window">
      <div className="messages-container">
        {messages.map((message, index) => (
          <div key={message.id ?? index}>
            <Message message={message} />

            {message.products?.length > 0 && (
              <div className="product-list">
                {message.products.map((product, productIndex) => (
                  <ProductCard
                    key={product.id ?? productIndex}
                    product={product}
                  />
                ))}
              </div>
            )}
          </div>
        ))}

        {isLoading && (
          <div className="typing-indicator">
            <span></span>
            <span></span>
            <span></span>
            <p>SAGO is thinking...</p>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>
    </div>
  );
}

export default ChatWindow;
