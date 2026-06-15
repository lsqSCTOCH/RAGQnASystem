const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api";

export function getToken() {
  return localStorage.getItem("ragqna_token") || "";
}

export function setToken(token) {
  if (token) {
    localStorage.setItem("ragqna_token", token);
  } else {
    localStorage.removeItem("ragqna_token");
  }
}

export function getStoredUser() {
  const raw = localStorage.getItem("ragqna_user");
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

export function setStoredUser(user) {
  if (user) {
    localStorage.setItem("ragqna_user", JSON.stringify(user));
  } else {
    localStorage.removeItem("ragqna_user");
  }
}

async function parseResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await response.json()
    : await response.text();
  if (!response.ok) {
    const detail = typeof data === "object" ? data.detail : data;
    throw new Error(detail || `HTTP ${response.status}`);
  }
  return data;
}

export async function apiRequest(path, options = {}) {
  const headers = new Headers(options.headers || {});
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (options.body && !(options.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers,
  });
  return parseResponse(response);
}

export const api = {
  async login(username, password) {
    return apiRequest("/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    });
  },
  async me() {
    return apiRequest("/auth/me");
  },
  async fullHealth() {
    return apiRequest("/health/full");
  },
  async chat(payload) {
    return apiRequest("/chat", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
  async chatStream(payload, handlers = {}) {
    const headers = new Headers({ "Content-Type": "application/json" });
    const token = getToken();
    if (token) headers.set("Authorization", `Bearer ${token}`);

    const response = await fetch(`${API_BASE_URL}/chat/stream`, {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
    });
    if (!response.ok || !response.body) {
      await parseResponse(response);
      return;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop() || "";

      for (const eventText of events) {
        const line = eventText.split("\n").find((item) => item.startsWith("data:"));
        if (!line) continue;
        const event = JSON.parse(line.slice(5).trim());
        if (event.type === "error") {
          throw new Error(event.message || "流式问答失败");
        }
        handlers.onEvent?.(event);
        if (event.type === "delta") handlers.onDelta?.(event.content || "");
        if (event.type === "metadata") handlers.onMetadata?.(event);
        if (event.type === "status") handlers.onStatus?.(event.message || "");
        if (event.type === "session") handlers.onSession?.(event.session_id || "");
        if (event.type === "done") handlers.onDone?.(event);
      }
    }
  },
  async listChatSessions() {
    return apiRequest("/chat/sessions");
  },
  async createChatSession(title = "新对话") {
    return apiRequest("/chat/sessions", {
      method: "POST",
      body: JSON.stringify({ title }),
    });
  },
  async loadChatSession(sessionId) {
    return apiRequest(`/chat/sessions/${encodeURIComponent(sessionId)}`);
  },
  async deleteChatSession(sessionId) {
    return apiRequest(`/chat/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
    });
  },
  async listDocuments(sessionId) {
    return apiRequest(`/documents?session_id=${encodeURIComponent(sessionId || "")}`);
  },
  async uploadDocument(file, sessionId) {
    const formData = new FormData();
    formData.append("file", file);
    return apiRequest(`/documents/upload?session_id=${encodeURIComponent(sessionId || "")}`, {
      method: "POST",
      body: formData,
    });
  },
  async deleteDocument(filename, sessionId) {
    return apiRequest(`/documents/${encodeURIComponent(filename)}?session_id=${encodeURIComponent(sessionId || "")}`, {
      method: "DELETE",
    });
  },
  async listKgJobs() {
    return apiRequest("/kg/import-jobs");
  },
  async importKg(file) {
    const formData = new FormData();
    formData.append("file", file);
    return apiRequest("/kg/import", {
      method: "POST",
      body: formData,
    });
  },
};
