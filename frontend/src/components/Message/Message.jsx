
import React, { useState } from "react";
import ReactMarkdown from "react-markdown";
import "./Message.css";

function Message({ message }) {
  const isUser = message.role === "user";
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(
        String(message.content ?? "")
      );

      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch (error) {
      console.error("Unable to copy message:", error);
    }
  };

  return (
    <div
      className={`message-row ${
        isUser ? "user-message" : "assistant-message"
      }`}
    >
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
          {isUser ? (
            message.content
          ) : (
            <ReactMarkdown>
              {String(message.content ?? "")}
            </ReactMarkdown>
          )}
        </div>

        <div className="message-actions">
          <button
            className={`copy-button ${copied ? "copied" : ""}`}
            onClick={handleCopy}
            title={copied ? "Copied!" : "Copy message"}
            aria-label="Copy message"
            type="button"
          >
            {copied ? "✓" : "📋"}
          </button>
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
