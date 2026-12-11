import React, { useState } from "react";

import Sidebar from "./components/Sidebar/Sidebar";
import ChatHeader from "./components/ChatHeader/ChatHeader";
import WelcomeSection from "./components/WelcomeSection/WelcomeSection";
import ChatWindow from "./components/ChatWindow/ChatWindow";
import ChatInput from "./components/ChatInput/ChatInput";

import {
  sendChatMessage,
  clearChatHistory
} from "./services/chatService";

import "./App.css";

function App() {
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);

  // Maintain one session ID throughout this browser session.
  const [sessionId] = useState(
    () => `sago_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`
  );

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
      const response = await sendChatMessage(
        trimmedMessage,
        sessionId
      );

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
      const errorMessage = {
        id: `${Date.now()}_error`,
        role: "assistant",
        content: "Sorry, I couldn't connect to SAGO right now. Please check whether the backend is running and try again."
      };

      setMessages((previousMessages) => [
        ...previousMessages,
        errorMessage
      ]);

    } finally {
      setIsLoading(false);
    }
  };

  const handleClearHistory = async () => {
    if (isLoading) return;

    try {
      await clearChatHistory(sessionId);
      setMessages([]);
    } catch (error) {
      console.error("Unable to clear chat history:", error);
      window.alert("Unable to clear conversation history. Please try again.");
    }
  };

  return (
    <div className="app-container">
      <Sidebar onClearHistory={handleClearHistory} />

      <main className="main-content">
        <ChatHeader />

        {messages.length === 0 ? (
          <WelcomeSection
            onSuggestionClick={handleSendMessage}
          />
        ) : (
          <ChatWindow
            messages={messages}
            isLoading={isLoading}
          />
        )}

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