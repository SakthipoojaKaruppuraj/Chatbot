
const API_BASE_URL = "http://127.0.0.1:8000";

let refreshPromise = null;

const getAuthHeaders = () => {
  const token = localStorage.getItem("sago_access_token");

  return {
    "Content-Type": "application/json",
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
  };
};

const handleResponse = async (response) => {
  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(data.detail || "Request failed.");
  }

  return data;
};

// Refresh only once, even if multiple requests receive 401 together.
const refreshAccessToken = async () => {
  if (!refreshPromise) {
    refreshPromise = (async () => {
      const response = await fetch(`${API_BASE_URL}/auth/refresh`, {
        method: "POST",
        credentials: "include",
      });

      const data = await handleResponse(response);

      if (!data.access_token) {
        throw new Error("Unable to refresh your session.");
      }

      localStorage.setItem("sago_access_token", data.access_token);

      return data.access_token;
    })().finally(() => {
      refreshPromise = null;
    });
  }

  return refreshPromise;
};

// Automatically refresh an expired or missing access token.
const authorizedFetch = async (url, options = {}) => {
  let token = localStorage.getItem("sago_access_token");

  if (!token) {
    try {
      token = await refreshAccessToken();
    } catch {
      localStorage.removeItem("sago_access_token");
      throw new Error("Session expired. Please log in again.");
    }
  }

  const makeRequest = (accessToken) =>
    fetch(url, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...options.headers,
        Authorization: `Bearer ${accessToken}`,
      },
      credentials: "include",
    });

  let response = await makeRequest(token);

  if (response.status === 401) {
    try {
      token = await refreshAccessToken();
      response = await makeRequest(token);
    } catch {
      localStorage.removeItem("sago_access_token");
      throw new Error("Session expired. Please log in again.");
    }
  }

  return handleResponse(response);
};

export const registerUser = async (email, password) => {
  const response = await fetch(`${API_BASE_URL}/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "include",
    body: JSON.stringify({ email, password }),
  });

  return handleResponse(response);
};

export const loginUser = async (email, password) => {
  const response = await fetch(`${API_BASE_URL}/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "include",
    body: JSON.stringify({ email, password }),
  });

  return handleResponse(response);
};

export const logoutUser = async () => {
  try {
    const response = await fetch(`${API_BASE_URL}/auth/logout`, {
      method: "POST",
      credentials: "include",
    });

    await handleResponse(response);
  } finally {
    localStorage.removeItem("sago_access_token");
  }
};

export const getCurrentUser = async () => {
  return authorizedFetch(`${API_BASE_URL}/auth/me`);
};

export const sendChatMessage = async (message, sessionId, ownerId) => {
  return authorizedFetch(`${API_BASE_URL}/chat`, {
    method: "POST",
    body: JSON.stringify({
      message,
      session_id: sessionId,
      owner_id: ownerId,
    }),
  });
};

export const clearChatHistory = async (sessionId) => {
  return authorizedFetch(`${API_BASE_URL}/clear`, {
    method: "POST",
    body: JSON.stringify({
      session_id: sessionId,
    }),
  });
};

export const getChatHistory = async (sessionId) => {
  return authorizedFetch(
    `${API_BASE_URL}/history/${encodeURIComponent(sessionId)}`
  );
};

export const getConversations = async () => {
  return authorizedFetch(`${API_BASE_URL}/conversations`);
};
