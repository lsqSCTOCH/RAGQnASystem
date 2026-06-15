import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  BookOpen,
  Database,
  LogOut,
  MessageSquare,
  Shield,
} from "lucide-react";
import { api, getStoredUser, getToken, setStoredUser, setToken } from "./api/client";
import { LoginPage } from "./pages/LoginPage";
import { ChatPage } from "./pages/ChatPage";
import { AdminKgPage } from "./pages/AdminKgPage";
import { StatusPage } from "./pages/StatusPage";
import "./styles.css";

const NAV_ITEMS = [
  { id: "chat", label: "智能问答", icon: MessageSquare },
  { id: "kg", label: "知识图谱", icon: Database, adminOnly: true },
  { id: "status", label: "系统状态", icon: Activity },
];

function AppShell({ user, onLogout }) {
  const [activePage, setActivePage] = useState("chat");
  const navItems = useMemo(
    () => NAV_ITEMS.filter((item) => !item.adminOnly || user.is_admin).filter((item) => !item.userOnly || !user.is_admin),
    [user.is_admin],
  );

  useEffect(() => {
    if (!navItems.some((item) => item.id === activePage)) {
      setActivePage("chat");
    }
  }, [activePage, navItems]);

  const initial = user.is_admin ? "A" : (user.username || "U").slice(0, 1).toUpperCase();

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <BookOpen size={22} />
          </div>
          <div>
            <div className="brand-title">医疗智能问答</div>
            <div className="brand-subtitle">KG + Document RAG</div>
          </div>
        </div>

        <div className="user-panel">
          <div className={user.is_admin ? "avatar admin" : "avatar"}>{initial}</div>
          <div className="user-meta">
            <div className="user-name">{user.username}</div>
            <div className="user-role">
              {user.is_admin ? <Shield size={14} /> : <Activity size={14} />}
              {user.is_admin ? "管理员" : "普通用户"}
            </div>
          </div>
        </div>

        <nav className="nav-list">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                className={activePage === item.id ? "nav-item active" : "nav-item"}
                onClick={() => setActivePage(item.id)}
                type="button"
              >
                <Icon size={18} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <button className="logout-button" type="button" onClick={onLogout}>
          <LogOut size={18} />
          退出登录
        </button>
      </aside>

      <main className="main-panel">
        {activePage === "chat" && <ChatPage user={user} />}
        {activePage === "kg" && user.is_admin && <AdminKgPage />}
        {activePage === "status" && <StatusPage />}
      </main>
    </div>
  );
}

function App() {
  const [user, setUser] = useState(getStoredUser());
  const [checking, setChecking] = useState(Boolean(getToken()));

  useEffect(() => {
    if (!getToken()) {
      setChecking(false);
      return;
    }
    api.me()
      .then((data) => {
        setStoredUser(data);
        setUser(data);
      })
      .catch(() => {
        setToken("");
        setStoredUser(null);
        setUser(null);
      })
      .finally(() => setChecking(false));
  }, []);

  function handleLogin(loginResult) {
    setToken(loginResult.access_token);
    setStoredUser(loginResult.user);
    setUser(loginResult.user);
  }

  function handleLogout() {
    setToken("");
    setStoredUser(null);
    setUser(null);
  }

  if (checking) {
    return (
      <div className="center-screen">
        <div className="loading-dot" />
        正在连接服务...
      </div>
    );
  }

  if (!user) {
    return <LoginPage onLogin={handleLogin} />;
  }

  return <AppShell user={user} onLogout={handleLogout} />;
}

createRoot(document.getElementById("root")).render(<App />);
