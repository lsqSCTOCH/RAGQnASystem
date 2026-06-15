import { CircleAlert } from "lucide-react";

export function ErrorNotice({ error }) {
  if (!error) return null;
  const info = typeof error === "string"
    ? { title: "操作失败", message: error, suggestion: "", raw: error }
    : error;

  return (
    <div className="error-notice">
      <div className="error-notice-head">
        <CircleAlert size={18} />
        <strong>{info.title}</strong>
      </div>
      <div className="error-notice-body">{info.message}</div>
      {info.suggestion && <div className="error-notice-suggestion">{info.suggestion}</div>}
      {info.raw && info.raw !== info.message && (
        <details className="error-raw">
          <summary>查看原始错误</summary>
          <pre>{info.raw}</pre>
        </details>
      )}
    </div>
  );
}
