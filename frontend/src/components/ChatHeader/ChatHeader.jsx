import React from "react";
import "./ChatHeader.css";

function ChatHeader() {
  return (
    <header className="chat-header">
      <div className="chat-header-left">
        <h2>SAGO Assistant</h2>
        <p>Your Product Intelligence Assistant</p>
      </div>

      <div className="chat-status">
        <span className="status-indicator"></span>
        <span>Online</span>
      </div>
    </header>
  );
}

export default ChatHeader;