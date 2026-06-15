import { useEffect, useState } from "react";
import { Activity, CheckCircle2, CircleAlert, CircleX, RefreshCw } from "lucide-react";
import { api } from "../api/client";
import { ErrorNotice } from "../components/ErrorNotice";
import { friendlyError } from "../utils/errors";

const STATUS_META = {
  ok: { label: "正常", icon: CheckCircle2 },
  warning: { label: "警告", icon: CircleAlert },
  error: { label: "异常", icon: CircleX },
};

function statusLabel(status) {
  return STATUS_META[status]?.label || status || "未知";
}

export function StatusPage() {
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function loadHealth() {
    setError("");
    setLoading(true);
    try {
      const result = await api.fullHealth();
      setHealth(result);
    } catch (exc) {
      setError(friendlyError(exc, "读取系统状态失败"));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadHealth();
  }, []);

  return (
    <section className="workspace">
      <header className="page-header">
        <div>
          <h2>系统状态</h2>
          <p>检查 API、PostgreSQL、Neo4j、Milvus、Redis 和 LLM 服务连接</p>
        </div>
        <button className="secondary-button" disabled={loading} onClick={loadHealth} type="button">
          <RefreshCw size={17} />
          刷新
        </button>
      </header>

      <ErrorNotice error={error} />

      <div className={`overall-status ${health?.status || "unknown"}`}>
        <Activity size={22} />
        <div>
          <div className="overall-title">整体状态：{statusLabel(health?.status)}</div>
          <div className="overall-subtitle">服务异常时，可先根据这里的 detail 排查 Docker、端口或配置。</div>
        </div>
      </div>

      <div className="status-grid">
        {(health?.services || []).map((service) => {
          const Icon = STATUS_META[service.status]?.icon || CircleAlert;
          return (
            <div className={`status-card ${service.status}`} key={service.name}>
              <div className="status-card-head">
                <Icon size={20} />
                <div>
                  <div className="status-name">{service.name}</div>
                  <div className="status-badge">{statusLabel(service.status)}</div>
                </div>
              </div>
              {service.detail && <div className="status-detail">{service.detail}</div>}
            </div>
          );
        })}
        {!health?.services?.length && (
          <div className="empty-state">暂未获取到系统状态。</div>
        )}
      </div>
    </section>
  );
}
