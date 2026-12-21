const API_BASE_URL = "http://127.0.0.1:8000";

export const sendChatMessage = async (message, sessionId) => {
  try {
    const response = await fetch(`${API_BASE_URL}/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        message: message,
        session_id: sessionId,
      }),
    });

    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || "Unable to get chatbot response.");
    }

    return await response.json();
  } catch (error) {
    console.error("Chat API Error:", error);
    throw error;
  }
};

export const clearChatHistory = async (sessionId) => {
  try {
    const response = await fetch(`${API_BASE_URL}/clear`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        session_id: sessionId,
      }),
    });

    if (!response.ok) {
      throw new Error("Unable to clear conversation history.");
    }

    return await response.json();
  } catch (error) {
    console.error("Clear History API Error:", error);
    throw error;
  }
};

export const getChatHistory = async (sessionId) => {
  try {
    const response = await fetch(
      `${API_BASE_URL}/history/${encodeURIComponent(sessionId)}`
    );

    if (!response.ok) {
      throw new Error("Unable to retrieve conversation history.");
    }

    return await response.json();

  } catch (error) {
    console.error("Get History API Error:", error);
    throw error;
  }
};