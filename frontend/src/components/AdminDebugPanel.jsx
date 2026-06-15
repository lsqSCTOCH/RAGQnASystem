import { useMemo, useState } from "react";
import { Bug, Database, FileSearch, GitBranch, Network, Tags } from "lucide-react";

const TABS = [
  { id: "router", label: "Router", icon: GitBranch },
  { id: "entities", label: "实体", icon: Tags },
  { id: "kg", label: "KG证据", icon: Database },
  { id: "documents", label: "文档证据", icon: FileSearch },
  { id: "rag", label: "RAG", icon: Network },
];

function EmptyDebug() {
  return <div className="debug-empty">暂无调试信息。请打开“调试信息”后发送一个问题。</div>;
}

function JsonView({ value }) {
  if (value === undefined || value === null || value === "" || (typeof value === "object" && Object.keys(value).length === 0)) {
    return <EmptyDebug />;
  }
  return <pre className="debug-json">{JSON.stringify(value, null, 2)}</pre>;
}

function TextView({ value }) {
  if (!value) return <EmptyDebug />;
  return <div className="debug-text">{value}</div>;
}

function RouterView({ debug }) {
  const route = debug.query_route || {};
  if (!Object.keys(route).length) return <EmptyDebug />;
  return (
    <div className="debug-stack">
      <div className="debug-route-card">
        <span className="debug-route-name">{route.route || "UNKNOWN"}</span>
        <span>{route.is_medical ? "医疗相关" : "非医疗问题"}</span>
      </div>
      <div className="debug-kv">
        <span>使用 KG</span>
        <strong>{route.use_kg ? "是" : "否"}</strong>
        <span>使用文档</span>
        <strong>{route.use_doc ? "是" : "否"}</strong>
        <span>原因</span>
        <strong>{route.reason || "-"}</strong>
      </div>
    </div>
  );
}

function EntitiesView({ debug }) {
  const value = debug.entities;
  if (!value) return <EmptyDebug />;
  if (typeof value === "string") {
    return <TextView value={value} />;
  }
  return <JsonView value={value} />;
}

function RagView({ debug }) {
  const trace = debug.rag_trace || {};
  const chunks = trace.retrieved_chunks || trace.initial_retrieved_chunks || [];
  return (
    <div className="debug-stack">
      <JsonView value={trace} />
      {chunks.length > 0 && (
        <div className="debug-chunks">
          <div className="debug-section-title">命中文档片段</div>
          {chunks.slice(0, 5).map((chunk, index) => (
            <div className="debug-chunk" key={chunk.chunk_id || index}>
              <div className="debug-chunk-title">
                {chunk.original_filename || chunk.filename || "未知文档"}
              </div>
              <div className="debug-chunk-meta">
                page={chunk.page_number} · L{chunk.chunk_level} · score={Number(chunk.score || 0).toFixed(4)}
              </div>
              <p>{chunk.text || ""}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function AdminDebugPanel({ debug }) {
  const [activeTab, setActiveTab] = useState("router");
  const hasDebug = useMemo(() => debug && Object.keys(debug).length > 0, [debug]);

  function renderContent() {
    if (!hasDebug) return <EmptyDebug />;
    if (activeTab === "router") return <RouterView debug={debug} />;
    if (activeTab === "entities") return <EntitiesView debug={debug} />;
    if (activeTab === "kg") return <TextView value={debug.kg_knowledge} />;
    if (activeTab === "documents") return <TextView value={debug.doc_knowledge} />;
    if (activeTab === "rag") return <RagView debug={debug} />;
    return <JsonView value={debug} />;
  }

  return (
    <aside className="debug-panel">
      <div className="debug-title">
        <Bug size={18} />
        调试信息
      </div>
      <div className="debug-tabs">
        {TABS.map((tab) => {
          const Icon = tab.icon;
          return (
            <button
              className={activeTab === tab.id ? "debug-tab active" : "debug-tab"}
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              type="button"
            >
              <Icon size={15} />
              {tab.label}
            </button>
          );
        })}
      </div>
      <div className="debug-content">{renderContent()}</div>
    </aside>
  );
}
