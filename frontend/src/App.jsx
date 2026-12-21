
import React, { useState } from "react";

import Sidebar from "./components/Sidebar/Sidebar";
import ChatHeader from "./components/ChatHeader/ChatHeader";
import WelcomeSection from "./components/WelcomeSection/WelcomeSection";
import ChatWindow from "./components/ChatWindow/ChatWindow";
import ChatInput from "./components/ChatInput/ChatInput";

import {
  sendChatMessage,
  clearChatHistory,
  getChatHistory
} from "./services/chatService";

import "./App.css";

function App() {
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);

  const [sessionId] = useState(
    () => `sago_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`
  );

  // Send a message to SAGO
  const handleSendMessage = async (text) => {
    const trimmedMessage = text.trim();

    if (!trimmedMessage || isLoading) return;

    const userMessage = {
      id: `${Date.now()}_user`,
      role: "user",
      content: trimmedMessage
    };

    setMessages((previousMessages) => [
      ...previousMessages,
      userMessage
    ]);

    setIsLoading(true);

    try {
      const response = await sendChatMessage(trimmedMessage, sessionId);

      const assistantMessage = {
        id: `${Date.now()}_assistant`,
        role: "assistant",
        content: response.bot_response
      };

      setMessages((previousMessages) => [
        ...previousMessages,
        assistantMessage
      ]);

    } catch (error) {
      console.error("Chat API Error:", error);

      setMessages((previousMessages) => [
        ...previousMessages,
        {
          id: `${Date.now()}_error`,
          role: "assistant",
          content:
            "Sorry, I couldn't connect to SAGO right now. Please check whether the backend is running and try again."
        }
      ]);

    } finally {
      setIsLoading(false);
    }
  };

  // Retrieve conversation history
  const handleShowHistory = async () => {
    if (isLoading) return;

    try {
      const response = await getChatHistory(sessionId);

      const historyMessages = (response.history || []).flatMap(
        (turn, index) => [
          {
            id: `history_${index}_user`,
            role: "user",
            content: turn.user
          },
          {
            id: `history_${index}_assistant`,
            role: "assistant",
            content: turn.assistant
          }
        ]
      );

      setMessages(historyMessages);

    } catch (error) {
      console.error("Unable to retrieve chat history:", error);
      window.alert(
        "Unable to retrieve conversation history. Please try again."
      );
    }
  };

  // Clear conversation history
  const handleClearHistory = async () => {
    if (isLoading) return;

    try {
      await clearChatHistory(sessionId);
      setMessages([]);

    } catch (error) {
      console.error("Unable to clear chat history:", error);
      window.alert(
        "Unable to clear conversation history. Please try again."
      );
    }
  };

  return (
    <div className="app-container">

      <Sidebar
        onClearHistory={handleClearHistory}
        onShowHistory={handleShowHistory}
      />

      <main className="main-content">

        <ChatHeader />

        {/* Welcome section with three suggestion cards */}
        {messages.length === 0 && (
          <WelcomeSection
            onSuggestionClick={handleSendMessage}
          />
        )}

        {/* Chat messages */}
        <ChatWindow
          messages={messages}
          isLoading={isLoading}
        />

        {/* Chat input */}
        <div className="chat-input-wrapper">

          <ChatInput
            onSendMessage={handleSendMessage}
            disabled={isLoading}
          />

          <p className="input-footer">
            SAGO provides product insights to help you make informed decisions.
          </p>

        </div>

      </main>
    </div>
  );
}

export default App;
