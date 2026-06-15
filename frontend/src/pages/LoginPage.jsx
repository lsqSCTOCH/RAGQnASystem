import { useState } from "react";
import { Lock, LogIn, UserRound } from "lucide-react";
import { api } from "../api/client";
import { ErrorNotice } from "../components/ErrorNotice";
import { friendlyError } from "../utils/errors";

export function LoginPage({ onLogin }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(event) {
    event.preventDefault();
    setError("");
    setLoading(true);
    try {
      const result = await api.login(username.trim(), password);
      onLogin(result);
    } catch (exc) {
      setError(friendlyError(exc, "登录失败"));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="login-screen">
      <section className="login-panel">
        <div className="login-heading">
          <div className="login-mark">
            <LogIn size={24} />
          </div>
          <div>
            <h1>医疗智能问答系统</h1>
            <p>登录后进入知识图谱与个人文档问答工作台</p>
          </div>
        </div>

        <form className="login-form" onSubmit={handleSubmit}>
          <label>
            <span>用户名</span>
            <div className="input-wrap">
              <UserRound size={18} />
              <input
                value={username}
                onChange={(event) => setUsername(event.target.value)}
                autoComplete="username"
                placeholder="请输入用户名"
              />
            </div>
          </label>

          <label>
            <span>密码</span>
            <div className="input-wrap">
              <Lock size={18} />
              <input
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                autoComplete="current-password"
                placeholder="请输入密码"
                type="password"
              />
            </div>
          </label>

          <ErrorNotice error={error} />

          <button className="primary-button full" disabled={loading} type="submit">
            {loading ? "登录中..." : "登录"}
          </button>
        </form>
      </section>
    </div>
  );
}
