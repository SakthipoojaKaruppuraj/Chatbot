
import React from "react";
import "./Sidebar.css";

function Sidebar({
  conversations = [],
  activeSessionId,
  onNewChat,
  onSelectConversation,
  onClearHistory,
}) {
  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-logo">S</div>
        <div className="brand-details">
          <h2>SAGO</h2>
          <p>Product Intelligence</p>
        </div>
      </div>

      <div className="sidebar-menu">
        <button
          className="sidebar-menu-item new-chat-button"
          onClick={onNewChat}
        >
          <span>＋</span>
          <span>New Chat</span>
        </button>

        <div className="conversation-section">
          <p className="conversation-heading">CHAT HISTORY</p>

          <div className="conversation-list">
            {conversations.length === 0 ? (
              <p className="empty-history">
                No conversations yet
              </p>
            ) : (
              conversations.map((conversation) => (
                <button
                  key={conversation.session_id}
                  className={`conversation-item ${
                    activeSessionId === conversation.session_id
                      ? "active"
                      : ""
                  }`}
                  onClick={() =>
                    onSelectConversation(conversation.session_id)
                  }
                  title={conversation.title}
                >
                  <span className="conversation-icon">◷</span>
                  <span className="conversation-title">
                    {conversation.title}
                  </span>
                </button>
              ))
            )}
          </div>
        </div>

        <button
          className="sidebar-menu-item clear-history"
          onClick={onClearHistory}
        >
          <span>⌫</span>
          <span>Clear History</span>
        </button>
      </div>
    </aside>
  );
}

export default Sidebar;
