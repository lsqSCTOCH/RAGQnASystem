import { useEffect, useMemo, useState } from "react";
import { Bot, FileSearch, MessageSquarePlus, RefreshCw, Send, Trash2, Upload, UserRound } from "lucide-react";
import { api } from "../api/client";
import { AdminDebugPanel } from "../components/AdminDebugPanel";
import { ErrorNotice } from "../components/ErrorNotice";
import { friendlyError } from "../utils/errors";

const WELCOME_MESSAGE = {
  role: "assistant",
  content: "您好，我是医疗智能问答助手。您可以描述症状、疾病、用药或检查相关问题，我会结合知识库信息为您整理参考答案。",
  references: [],
};

function References({ references }) {
  if (!references?.length) return null;
  return (
    <details className="reference-box">
      <summary>
        <FileSearch size={16} />
        参考资料
      </summary>
      <div className="reference-list">
        {references.map((item) => (
          <div className="reference-item" key={item.chunk_id || `${item.filename}-${item.index}`}>
            <div className="reference-title">
              [{item.index}] {item.filename}
            </div>
            <div className="reference-meta">
              页码 {item.page_number} · 相关度 {item.score} · L{item.chunk_level}
              {item.auto_merged ? ` · ${item.merge_level}` : ""}
            </div>
            {item.snippet && <p>{item.snippet}</p>}
          </div>
        ))}
      </div>
    </details>
  );
}

export function ChatPage({ user }) {
  const [messages, setMessages] = useState([WELCOME_MESSAGE]);
  const [input, setInput] = useState("");
  const [sessionId, setSessionId] = useState("");
  const [sessions, setSessions] = useState([]);
  const [includeDebug, setIncludeDebug] = useState(false);
  const [loading, setLoading] = useState(false);
  const [statusText, setStatusText] = useState("");
  const [sessionLoading, setSessionLoading] = useState(false);
  const [documents, setDocuments] = useState([]);
  const [documentFile, setDocumentFile] = useState(null);
  const [documentLoading, setDocumentLoading] = useState(false);
  const [error, setError] = useState("");

  const lastDebug = useMemo(() => {
    const assistantMessages = messages.filter((item) => item.role === "assistant" && item.debug);
    return assistantMessages.at(-1)?.debug || {};
  }, [messages]);

  function normalizeMessages(apiMessages) {
    if (!apiMessages?.length) {
      return [WELCOME_MESSAGE];
    }
    return apiMessages.map((message) => ({
      role: message.role,
      content: message.content,
      references: message.references || [],
      route: message.route || {},
      debug: message.debug || {},
    }));
  }

  async function loadSessions({ selectFirst = false } = {}) {
    setSessionLoading(true);
    try {
      const result = await api.listChatSessions();
      const nextSessions = result.sessions || [];
      setSessions(nextSessions);
      if (selectFirst && !sessionId && nextSessions.length > 0) {
        await loadSession(nextSessions[0].session_id);
      }
    } catch (exc) {
      setError(friendlyError(exc, "读取历史会话失败"));
    } finally {
      setSessionLoading(false);
    }
  }

  async function loadSession(nextSessionId) {
    if (!nextSessionId || loading) return;
    setError("");
    setSessionLoading(true);
    try {
      const result = await api.loadChatSession(nextSessionId);
      setSessionId(result.session_id);
      setMessages(normalizeMessages(result.messages || []));
      await loadDocuments(result.session_id);
    } catch (exc) {
      setError(friendlyError(exc, "加载会话失败"));
    } finally {
      setSessionLoading(false);
    }
  }

  async function handleNewSession() {
    if (loading) return;
    setError("");
    setSessionLoading(true);
    try {
      const result = await api.createChatSession("新对话");
      setSessionId(result.session_id);
      setMessages([WELCOME_MESSAGE]);
      await loadDocuments(result.session_id);
      await loadSessions();
    } catch (exc) {
      setError(friendlyError(exc, "新建会话失败"));
    } finally {
      setSessionLoading(false);
    }
  }

  async function handleDeleteSession(event, targetSessionId) {
    event.stopPropagation();
    if (!targetSessionId || loading) return;
    setError("");
    setSessionLoading(true);
    try {
      await api.deleteChatSession(targetSessionId);
      const result = await api.listChatSessions();
      const nextSessions = result.sessions || [];
      setSessions(nextSessions);
      if (targetSessionId === sessionId) {
        if (nextSessions.length > 0) {
          await loadSession(nextSessions[0].session_id);
        } else {
          setSessionId("");
          setMessages([WELCOME_MESSAGE]);
          setDocuments([]);
        }
      }
    } catch (exc) {
      setError(friendlyError(exc, "删除会话失败"));
    } finally {
      setSessionLoading(false);
    }
  }

  useEffect(() => {
    loadSessions({ selectFirst: true });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function loadDocuments(targetSessionId = sessionId) {
    if (user.is_admin || !targetSessionId) {
      setDocuments([]);
      return;
    }
    setDocumentLoading(true);
    try {
      const result = await api.listDocuments(targetSessionId);
      setDocuments(result.documents || []);
    } catch (exc) {
      setError(friendlyError(exc, "读取本对话文档失败"));
    } finally {
      setDocumentLoading(false);
    }
  }

  async function ensureSession() {
    if (sessionId) return sessionId;
    const result = await api.createChatSession("新对话");
    setSessionId(result.session_id);
    setMessages([WELCOME_MESSAGE]);
    await loadSessions();
    return result.session_id;
  }

  async function handleDocumentUpload(event) {
    event.preventDefault();
    if (!documentFile || documentLoading || user.is_admin) return;
    setError("");
    setDocumentLoading(true);
    try {
      const targetSessionId = await ensureSession();
      await api.uploadDocument(documentFile, targetSessionId);
      setDocumentFile(null);
      event.target.reset();
      await loadDocuments(targetSessionId);
    } catch (exc) {
      setError(friendlyError(exc, "文档上传失败"));
    } finally {
      setDocumentLoading(false);
    }
  }

  async function handleDocumentDelete(filename) {
    if (!filename || !sessionId || documentLoading) return;
    setError("");
    setDocumentLoading(true);
    try {
      await api.deleteDocument(filename, sessionId);
      await loadDocuments(sessionId);
    } catch (exc) {
      setError(friendlyError(exc, "删除文档失败"));
    } finally {
      setDocumentLoading(false);
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    const question = input.trim();
    if (!question || loading) return;

    setError("");
    setStatusText("");
    setInput("");
    const assistantMessageId = `assistant-${Date.now()}`;
    setMessages((items) => [
      ...items,
      { role: "user", content: question },
      {
        id: assistantMessageId,
        role: "assistant",
        content: "",
        references: [],
        route: {},
        debug: {},
      },
    ]);
    setLoading(true);
    try {
      await api.chatStream(
        {
          message: question,
          session_id: sessionId || null,
          include_debug: includeDebug,
        },
        {
          onSession: (nextSessionId) => {
            if (nextSessionId) setSessionId(nextSessionId);
          },
          onStatus: (status) => setStatusText(status),
          onDelta: (content) => {
            setMessages((items) =>
              items.map((item) =>
                item.id === assistantMessageId
                  ? { ...item, content: `${item.content || ""}${content}` }
                  : item,
              ),
            );
          },
          onMetadata: (event) => {
            setMessages((items) =>
              items.map((item) =>
                item.id === assistantMessageId
                  ? {
                      ...item,
                      references: event.references || [],
                      route: event.route || {},
                      debug: event.debug || {},
                    }
                  : item,
              ),
            );
          },
          onDone: (event) => {
            setMessages((items) =>
              items.map((item) =>
                item.id === assistantMessageId
                  ? {
                      ...item,
                      content: event.answer || item.content,
                      references: event.references || item.references || [],
                      route: event.route || item.route || {},
                      debug: event.debug || item.debug || {},
                    }
                  : item,
              ),
            );
          },
        },
      );
      await loadSessions();
    } catch (exc) {
      setError(friendlyError(exc, "问答处理失败"));
      setMessages((items) =>
        items.map((item) =>
          item.id === assistantMessageId && !item.content
            ? { ...item, content: "回答生成失败，请稍后重试。" }
            : item,
        ),
      );
    } finally {
      setLoading(false);
      setStatusText("");
    }
  }

  return (
    <section className={user.is_admin ? "page-grid chat-grid has-debug" : "page-grid chat-grid"}>
      <aside className="session-panel">
        <div className="session-header">
          <div>
            <h3>历史会话</h3>
            <span>{sessions.length} 个会话</span>
          </div>
          <div className="session-actions">
            <button
              className="icon-button"
              disabled={sessionLoading}
              onClick={() => loadSessions()}
              title="刷新会话"
              type="button"
            >
              <RefreshCw size={17} />
            </button>
            <button
              className="icon-button primary"
              disabled={sessionLoading}
              onClick={handleNewSession}
              title="新建会话"
              type="button"
            >
              <MessageSquarePlus size={17} />
            </button>
          </div>
        </div>

        <div className="session-list">
          {sessions.length === 0 ? (
            <div className="empty-state compact">暂无历史会话。</div>
          ) : (
            sessions.map((session) => (
              <div
                className={session.session_id === sessionId ? "session-item-row active" : "session-item-row"}
                key={session.session_id}
              >
                <button
                  className="session-item"
                  onClick={() => loadSession(session.session_id)}
                  type="button"
                >
                  <span className="session-title">{session.title || "新对话"}</span>
                  <span className="session-meta">
                    {session.message_count} 条消息 · {new Date(session.updated_at).toLocaleString()}
                  </span>
                </button>
                <button
                  className="session-delete"
                  onClick={(event) => handleDeleteSession(event, session.session_id)}
                  type="button"
                  title="删除会话"
                >
                  <Trash2 size={15} />
                </button>
              </div>
            ))
          )}
        </div>

        {!user.is_admin && (
          <div className="conversation-docs">
            <div className="conversation-docs-header">
              <div>
                <h3>本对话文档</h3>
                <span>{documents.length} 个文档</span>
              </div>
              <button
                className="icon-button"
                disabled={documentLoading || !sessionId}
                onClick={() => loadDocuments()}
                title="刷新文档"
                type="button"
              >
                <RefreshCw size={16} />
              </button>
            </div>

            <form className="conversation-upload" onSubmit={handleDocumentUpload}>
              <label className="mini-file-picker">
                <Upload size={15} />
                <span>{documentFile ? documentFile.name : "选择文档"}</span>
                <input
                  accept=".txt,.md,.pdf,.docx,.xlsx,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,image/*"
                  disabled={documentLoading}
                  onChange={(event) => setDocumentFile(event.target.files?.[0] || null)}
                  type="file"
                />
              </label>
              <button
                className="secondary-button compact"
                disabled={!documentFile || documentLoading}
                type="submit"
              >
                上传
              </button>
            </form>

            <div className="conversation-doc-list">
              {documents.length === 0 ? (
                <div className="empty-state compact">当前对话还没有文档。</div>
              ) : (
                documents.map((doc) => (
                  <div className="conversation-doc-item" key={doc.filename}>
                    <div>
                      <strong>{doc.display_name || doc.filename}</strong>
                      <span>{doc.leaf_chunks} 个可检索分块</span>
                    </div>
                    <button
                      className="session-delete"
                      disabled={documentLoading}
                      onClick={() => handleDocumentDelete(doc.filename)}
                      title="删除文档"
                      type="button"
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        )}
      </aside>

      <div className="workspace">
        <header className="page-header">
          <div>
            <h2>智能问答</h2>
            <p>基于医疗知识图谱和个人文档检索生成回答</p>
          </div>
          {user.is_admin && (
            <label className="switch-row">
              <input
                checked={includeDebug}
                onChange={(event) => setIncludeDebug(event.target.checked)}
                type="checkbox"
              />
              调试信息
            </label>
          )}
        </header>

        <div className="chat-list">
          {messages.map((message, index) => (
            <div className={`chat-message ${message.role}`} key={`${message.role}-${index}`}>
              <div className="message-icon">
                {message.role === "user" ? <UserRound size={18} /> : <Bot size={18} />}
              </div>
              <div className="message-body">
                <p>{message.content}</p>
                <References references={message.references} />
              </div>
            </div>
          ))}
          {loading && (
            <div className="chat-message assistant">
              <div className="message-icon"><Bot size={18} /></div>
              <div className="message-body muted">{statusText || "正在生成回答..."}</div>
            </div>
          )}
        </div>

        <ErrorNotice error={error} />

        <form className="chat-input-bar" onSubmit={handleSubmit}>
          <input
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder="请输入医疗相关问题"
          />
          <button className="icon-button primary" disabled={loading} type="submit" title="发送">
            <Send size={19} />
          </button>
        </form>
      </div>

      {user.is_admin && <AdminDebugPanel debug={lastDebug} />}
    </section>
  );
}
