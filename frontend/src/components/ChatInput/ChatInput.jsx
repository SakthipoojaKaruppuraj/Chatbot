import React, { useState } from "react";
import "./ChatInput.css";

function ChatInput({ onSendMessage, disabled = false }) {
  const [message, setMessage] = useState("");

  const handleSubmit = (event) => {
    event.preventDefault();

    const trimmedMessage = message.trim();

    if (!trimmedMessage || disabled) return;

    onSendMessage(trimmedMessage);
    setMessage("");
  };

  return (
    <form className="chat-input-container" onSubmit={handleSubmit}>
      <input
        type="text"
        value={message}
        onChange={(event) => setMessage(event.target.value)}
        placeholder="Ask SAGO about any product..."
        disabled={disabled}
      />

      <button
        type="submit"
        className="send-button"
        disabled={disabled || !message.trim()}
        aria-label="Send message"
      >
        ➤
      </button>
    </form>
  );
}

export default ChatInput;