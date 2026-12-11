import React from "react";
import "./Message.css";

function Message({ message }) {
  const isUser = message.role === "user";

  return (
    <div className={`message-row ${isUser ? "user-message" : "assistant-message"}`}>
      {!isUser && (
        <div className="message-avatar assistant-avatar">
          S
        </div>
      )}

      <div className="message-content">
        <div className="message-sender">
          {isUser ? "You" : "SAGO"}
        </div>

        <div className="message-bubble">
          {message.content}
        </div>
      </div>

      {isUser && (
        <div className="message-avatar user-avatar">
          Y
        </div>
      )}
    </div>
  );
}

export default Message;