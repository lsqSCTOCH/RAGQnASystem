export function friendlyError(error, fallback = "操作失败") {
  const raw = typeof error === "string" ? error : error?.message || "";
  const text = raw || fallback;
  const lower = text.toLowerCase();

  if (lower.includes("failed to fetch") || lower.includes("networkerror")) {
    return {
      title: "无法连接后端服务",
      message: "请确认 FastAPI 后端已经启动，并且地址是 http://127.0.0.1:8000。",
      suggestion: "启动命令：.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload",
      raw: text,
    };
  }

  if (lower.includes("neo4j") || lower.includes("security.unauthorized") || lower.includes("invalid username or password")) {
    return {
      title: "Neo4j 连接失败",
      message: "知识图谱服务没有连接成功，可能是 Neo4j 未启动、端口不对，或账号密码配置不一致。",
      suggestion: "请打开系统状态页检查 neo4j；同时确认 config.py 或环境变量中的 NEO4J_PASSWORD。",
      raw: text,
    };
  }

  if (lower.includes("milvus") || lower.includes("collection") || lower.includes("19531")) {
    return {
      title: "Milvus 向量库异常",
      message: "文档 RAG 需要 Milvus 正常运行。如果上传、检索或删除文档失败，通常和 Milvus 服务有关。",
      suggestion: "请先启动 docker compose -f docker-compose.rag.yml up -d，然后在系统状态页检查 milvus。",
      raw: text,
    };
  }

  if (lower.includes("postgres") || lower.includes("sqlalchemy") || lower.includes("psycopg2") || lower.includes("15432")) {
    return {
      title: "PostgreSQL 数据库异常",
      message: "聊天历史、文档记录和导入记录依赖 PostgreSQL。数据库未启动或连接配置错误会导致该操作失败。",
      suggestion: "请启动 docker compose -f docker-compose.rag.yml up -d，并在系统状态页检查 postgres。",
      raw: text,
    };
  }

  if (lower.includes("ollama") || lower.includes("11434")) {
    return {
      title: "本地 Ollama 不可用",
      message: "云端 LLM 失败后会降级到 Ollama；如果 Ollama 没启动，回答生成可能失败。",
      suggestion: "请确认 Ollama 已启动，并且本地存在 fallback 模型 qwen:7b。",
      raw: text,
    };
  }

  if (lower.includes("cloud llm") || lower.includes("chat/completions") || lower.includes("jsondecodeerror")) {
    return {
      title: "云端 LLM 调用异常",
      message: "云端模型接口返回异常或配置不完整。系统会尝试降级到本地 Ollama。",
      suggestion: "请检查 CLOUD_LLM_BASE_URL、CLOUD_LLM_API_KEY、CLOUD_LLM_MODEL，或查看系统状态页。",
      raw: text,
    };
  }

  if (lower.includes("not authenticated") || lower.includes("invalid or expired token") || lower.includes("401")) {
    return {
      title: "登录状态已失效",
      message: "当前登录 token 不可用，请重新登录。",
      suggestion: "点击退出登录后重新进入系统。",
      raw: text,
    };
  }

  if (lower.includes("403") || text.includes("仅管理员") || text.includes("管理员")) {
    return {
      title: "没有操作权限",
      message: "当前账号没有执行该操作的权限。",
      suggestion: "请确认是否使用管理员账号，或切换到对应的功能页面。",
      raw: text,
    };
  }

  return {
    title: fallback,
    message: text,
    suggestion: "可以先打开系统状态页检查各服务是否正常。",
    raw: text,
  };
}
