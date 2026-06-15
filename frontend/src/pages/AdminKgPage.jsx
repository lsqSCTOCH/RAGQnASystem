import { useEffect, useState } from "react";
import { Database, RefreshCw, Upload } from "lucide-react";
import { api } from "../api/client";
import { ErrorNotice } from "../components/ErrorNotice";
import { friendlyError } from "../utils/errors";

export function AdminKgPage() {
  const [jobs, setJobs] = useState([]);
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  async function loadJobs() {
    setError("");
    setLoading(true);
    try {
      const result = await api.listKgJobs();
      setJobs(result.jobs || []);
    } catch (exc) {
      setError(friendlyError(exc, "读取导入记录失败"));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadJobs();
  }, []);

  async function handleImport(event) {
    event.preventDefault();
    if (!file) return;
    setError("");
    setMessage("");
    setLoading(true);
    try {
      const result = await api.importKg(file);
      setMessage(
        `知识图谱导入完成：疾病 ${result.diseases} 个，实体 ${result.entities} 个，关系 ${result.relationships} 条`,
      );
      setFile(null);
      await loadJobs();
    } catch (exc) {
      setError(friendlyError(exc, "知识图谱导入失败"));
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="workspace">
      <header className="page-header">
        <div>
          <h2>知识图谱</h2>
          <p>管理员上传结构化 JSON，将疾病、实体和关系增量写入 Neo4j</p>
        </div>
        <button className="secondary-button" onClick={loadJobs} type="button">
          <RefreshCw size={17} />
          刷新
        </button>
      </header>

      <form className="upload-panel" onSubmit={handleImport}>
        <label className="file-picker">
          <Upload size={20} />
          <span>{file ? file.name : "选择 .json 或 .jsonl 知识图谱文件"}</span>
          <input
            accept=".json,.jsonl"
            onChange={(event) => setFile(event.target.files?.[0] || null)}
            type="file"
          />
        </label>
        <button className="primary-button" disabled={!file || loading} type="submit">
          {loading ? "导入中..." : "导入 Neo4j"}
        </button>
      </form>

      {message && <div className="success-text">{message}</div>}
      <ErrorNotice error={error} />

      <div className="table-panel">
        <div className="table-header">
          <Database size={18} />
          最近导入记录
        </div>
        {jobs.length === 0 ? (
          <div className="empty-state">还没有知识图谱导入记录。</div>
        ) : (
          <div className="data-table kg-table">
            <div className="data-row head">
              <span>文件名</span>
              <span>导入人</span>
              <span>状态</span>
              <span>疾病</span>
              <span>实体</span>
              <span>关系</span>
              <span>时间</span>
            </div>
            {jobs.map((job, index) => (
              <div className="data-row" key={`${job.filename}-${job.updated_at}-${index}`}>
                <span className="strong">{job.filename}</span>
                <span>{job.imported_by || "-"}</span>
                <span>
                  <span className={`status-pill ${job.status}`}>{job.status}</span>
                </span>
                <span>{job.diseases}</span>
                <span>{job.entities}</span>
                <span>{job.relationships}</span>
                <span>{job.updated_at || "-"}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
