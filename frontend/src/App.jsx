
import { useCallback, useEffect, useState } from "react";

import Sidebar from "./components/Sidebar/Sidebar";
import ChatHeader from "./components/ChatHeader/ChatHeader";
import WelcomeSection from "./components/WelcomeSection/WelcomeSection";
import ChatWindow from "./components/ChatWindow/ChatWindow";
import ChatInput from "./components/ChatInput/ChatInput";

import {
  sendChatMessage,
  clearAllChatHistory,
  getChatHistory,
  getConversations,
  loginUser,
  registerUser,
  getCurrentUser,
  logoutUser,
} from "./services/chatService";

import "./App.css";

const createSessionId = () =>
  `sago_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

function App() {
  const [ownerId] = useState(() => {
    let savedOwnerId = localStorage.getItem("sago_owner_id");

    if (!savedOwnerId) {
      savedOwnerId = window.crypto?.randomUUID
        ? window.crypto.randomUUID()
        : `owner_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;

      localStorage.setItem("sago_owner_id", savedOwnerId);
    }

    return savedOwnerId;
  });

  const [user, setUser] = useState(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [authMode, setAuthMode] = useState("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [authError, setAuthError] = useState("");
  const [authSubmitting, setAuthSubmitting] = useState(false);

  const [sessionId, setSessionId] = useState("");
  const [messages, setMessages] = useState([]);
  const [conversations, setConversations] = useState([]);
  const [isLoading, setIsLoading] = useState(false);

  const refreshConversations = useCallback(async () => {
    const response = await getConversations();
    setConversations(response.conversations || []);
  }, []);

  const loadConversation = useCallback(async (selectedSessionId) => {
    const response = await getChatHistory(selectedSessionId);

    const historyMessages = (response.history || []).flatMap(
      (turn, index) => [
        {
          id: `history_${index}_user`,
          role: "user",
          content: turn.user,
        },
        {
          id: `history_${index}_assistant`,
          role: "assistant",
          content: turn.assistant,
        },
      ]
    );

    setMessages(historyMessages);
  }, []);

  const initializeUserChat = useCallback(async (currentUser) => {
    const userSessionKey = `sago_active_session_id_${currentUser.id}`;

    let savedSessionId = localStorage.getItem(userSessionKey);

    if (!savedSessionId) {
      savedSessionId = createSessionId();
      localStorage.setItem(userSessionKey, savedSessionId);
    }

    setSessionId(savedSessionId);

    try {
      await refreshConversations();
      await loadConversation(savedSessionId);
    } catch (error) {
      console.error("Unable to initialize chat history:", error);
    }
  }, [refreshConversations, loadConversation]);

  // Restore login using the access token or refresh cookie.
  useEffect(() => {
    let active = true;

    const initializeAuthentication = async () => {
      try {
        const currentUser = await getCurrentUser();

        if (!active) return;

        setUser(currentUser);
        await initializeUserChat(currentUser);
      } catch (error) {
        console.error("Authentication restoration failed:", error);
        localStorage.removeItem("sago_access_token");
      } finally {
        if (active) {
          setAuthLoading(false);
        }
      }
    };

    initializeAuthentication();

    return () => {
      active = false;
    };
  }, [initializeUserChat]);

  const handleAuthentication = async (event) => {
    event.preventDefault();

    if (authSubmitting) return;

    setAuthError("");
    setAuthSubmitting(true);

    try {
      const response =
        authMode === "register"
          ? await registerUser(email.trim(), password)
          : await loginUser(email.trim(), password);

      localStorage.setItem("sago_access_token", response.access_token);

      const currentUser = {
        id: response.user_id,
        email: response.email,
      };

      setUser(currentUser);
      setPassword("");

      await initializeUserChat(currentUser);
    } catch (error) {
      localStorage.removeItem("sago_access_token");
      setUser(null);
      setAuthError(error.message || "Authentication failed.");
    } finally {
      setAuthSubmitting(false);
    }
  };

  const handleLogout = async () => {
    try {
      await logoutUser();
    } catch (error) {
      console.error("Backend logout failed:", error);
    } finally {
      localStorage.removeItem("sago_access_token");

      setUser(null);
      setSessionId("");
      setMessages([]);
      setConversations([]);
      setPassword("");
      setAuthError("");
      setAuthMode("login");
    }
  };

  const handleNewChat = () => {
    if (isLoading || !user) return;

    const newSessionId = createSessionId();

    setSessionId(newSessionId);
    localStorage.setItem(
      `sago_active_session_id_${user.id}`,
      newSessionId
    );

    setMessages([]);
  };

  const handleSelectConversation = async (selectedSessionId) => {
    if (isLoading || selectedSessionId === sessionId) return;

    setSessionId(selectedSessionId);

    localStorage.setItem(
      `sago_active_session_id_${user.id}`,
      selectedSessionId
    );

    setMessages([]);

    try {
      await loadConversation(selectedSessionId);
    } catch (error) {
      console.error("Unable to load conversation:", error);
      window.alert("Unable to load this conversation. Please try again.");
    }
  };

  const handleSendMessage = async (text) => {
    const trimmedMessage = text.trim();

    if (!trimmedMessage || isLoading || !sessionId) return;

    const activeSessionId = sessionId;

    const userMessage = {
      id: `${Date.now()}_user`,
      role: "user",
      content: trimmedMessage,
    };

    setMessages((previousMessages) => [
      ...previousMessages,
      userMessage,
    ]);

    setIsLoading(true);

    try {
      const response = await sendChatMessage(
        trimmedMessage,
        activeSessionId,
        ownerId
      );

      const assistantMessage = {
        id: `${Date.now()}_assistant`,
        role: "assistant",
        content: response.bot_response,
      };

      setMessages((previousMessages) => [
        ...previousMessages,
        assistantMessage,
      ]);

      await refreshConversations();
    } catch (error) {
      console.error("Chat API Error:", error);

      setMessages((previousMessages) => [
        ...previousMessages,
        {
          id: `${Date.now()}_error`,
          role: "assistant",
          content: error.message.includes("Session expired")
            ? "Your session has expired. Please sign in again."
            : "Sorry, I couldn't connect to SAGO right now. Please try again.",
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleClearHistory = async () => {
    if (isLoading) return;

    try {
      await clearAllChatHistory();
      setMessages([]);
      setConversations([]);

      if (user) {
        const nextSessionId = createSessionId();
        localStorage.setItem(
          `sago_active_session_id_${user.id}`,
          nextSessionId
        );
        setSessionId(nextSessionId);
      }
    } catch (error) {
      console.error("Unable to clear chat history:", error);
      window.alert("Unable to clear conversation history. Please try again.");
    }
  };

  if (authLoading) {
    return (
      <div className="auth-loading">
        Loading SAGO...
      </div>
    );
  }

  if (!user) {
    return (
      <div className="auth-container">
        <form className="auth-card" onSubmit={handleAuthentication}>
          <div className="auth-brand">SAGO</div>

          <h1>
            {authMode === "login" ? "Welcome back" : "Create your account"}
          </h1>

          <p className="auth-subtitle">
            {authMode === "login"
              ? "Sign in to continue to Product Intelligence."
              : "Register to start your personalized product experience."}
          </p>

          <label htmlFor="email">Email address</label>
          <input
            id="email"
            type="email"
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            placeholder="Enter your email"
            required
          />

          <label htmlFor="password">Password</label>
          <input
            id="password"
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            placeholder="Enter your password"
            minLength={authMode === "register" ? 8 : 1}
            required
          />

          {authError && (
            <p className="auth-error">{authError}</p>
          )}

          <button
            type="submit"
            className="auth-submit"
            disabled={authSubmitting}
          >
            {authSubmitting
              ? "Please wait..."
              : authMode === "login"
                ? "Sign In"
                : "Create Account"}
          </button>

          <p className="auth-switch">
            {authMode === "login"
              ? "Don't have an account?"
              : "Already have an account?"}

            <button
              type="button"
              onClick={() => {
                setAuthMode(
                  authMode === "login" ? "register" : "login"
                );
                setAuthError("");
              }}
            >
              {authMode === "login" ? "Register" : "Sign In"}
            </button>
          </p>
        </form>
      </div>
    );
  }

  return (
    <div className="app-container">
      <Sidebar
        conversations={conversations}
        activeSessionId={sessionId}
        onNewChat={handleNewChat}
        onSelectConversation={handleSelectConversation}
        onClearHistory={handleClearHistory}
      />

      <main className="main-content">
        <div className="chat-topbar">
          <ChatHeader />
          <button
            className="logout-button"
            onClick={handleLogout}
          >
            Sign Out
          </button>
        </div>

        {messages.length === 0 && (
          <WelcomeSection onSuggestionClick={handleSendMessage} />
        )}

        <ChatWindow
          messages={messages}
          isLoading={isLoading}
        />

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
