
import React from "react";
import "./Sidebar.css";

function Sidebar({ onClearHistory, onShowHistory }) {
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
          className="sidebar-menu-item active"
          onClick={onShowHistory}
        >
          <span>◷</span>
          <span>Chat History</span>
        </button>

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
