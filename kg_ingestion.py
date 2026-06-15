"""管理员上传 JSON 导入 Neo4j 知识图谱。

该模块复用原 ``build_up_graph.py`` 的字段映射：

* JSON 字段 ``name/desc/cause/...`` -> 疾病节点属性；
* ``symptom/common_drug/check/...`` -> Neo4j 关系。

区别是：这里用于 Streamlit 管理员上传后的增量导入，不删除原图谱。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from db.database import SessionLocal, init_db
from db.models import KGImportJob


SUPPORTED_KG_SUFFIXES = {".json", ".jsonl"}


@dataclass
class KGImportResult:
    diseases: int = 0
    entities: int = 0
    relationships: int = 0
    skipped: int = 0

    def to_dict(self) -> dict:
        return {
            "diseases": self.diseases,
            "entities": self.entities,
            "relationships": self.relationships,
            "skipped": self.skipped,
        }


def save_uploaded_kg_file(uploaded_file, filename: str) -> Path:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_KG_SUFFIXES:
        raise ValueError("管理员知识图谱导入仅支持 .json 或 .jsonl 文件")
    upload_dir = Path("data/kg_uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    file_path = upload_dir / safe_name
    with file_path.open("wb") as f:
        f.write(uploaded_file.read())
    return file_path


def load_kg_records(file_path: str | Path) -> list[dict[str, Any]]:
    path = Path(file_path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        records = []
        for line in text.splitlines():
            line = line.strip().rstrip(",")
            if not line:
                continue
            records.append(json.loads(line))
        return records

    data = json.loads(text)
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    raise ValueError("JSON 顶层必须是对象或对象数组")


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        items = value
    else:
        items = [value]
    normalized: list[str] = []
    for item in items:
        if isinstance(item, list) and item:
            item = item[0]
        if not isinstance(item, str):
            continue
        item = item.strip()
        if item:
            normalized.append(item[:-3] if item.endswith("...") else item)
    return normalized


def _first(data: dict[str, Any], *keys: str):
    for key in keys:
        if key in data:
            return data.get(key)
    return None


def _append_entities(label: str, values: list[str]) -> None:
    if not values:
        return
    ent_dir = Path("data/ent_aug")
    ent_dir.mkdir(parents=True, exist_ok=True)
    path = ent_dir / f"{label}.txt"
    existing: set[str] = set()
    if path.is_file():
        existing = {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    merged = sorted(existing | {value for value in values if value})
    path.write_text("\n".join(merged), encoding="utf-8")


def _merge_node(graph, label: str, name: str, **properties) -> None:
    if not name:
        return
    props = {k: v for k, v in properties.items() if v is not None}
    graph.run(
        f"MERGE (n:{label} {{名称:$name}}) SET n += $props",
        name=name,
        props=props,
    )


def _merge_relation(graph, head_label: str, head: str, relation: str, tail_label: str, tail: str) -> None:
    if not head or not tail:
        return
    graph.run(
        (
            f"MERGE (a:{head_label} {{名称:$head}}) "
            f"MERGE (b:{tail_label} {{名称:$tail}}) "
            f"MERGE (a)-[r:{relation}]->(b)"
        ),
        head=head,
        tail=tail,
    )


def import_records_to_neo4j(graph, records: list[dict[str, Any]]) -> KGImportResult:
    result = KGImportResult()
    entity_cache: dict[str, set[str]] = {
        "疾病": set(),
        "药品": set(),
        "食物": set(),
        "检查项目": set(),
        "科目": set(),
        "疾病症状": set(),
        "治疗方法": set(),
        "药品商": set(),
    }
    for data in records:
        disease_name = str(_first(data, "name", "名称", "疾病") or "").strip()
        if not disease_name:
            result.skipped += 1
            continue
        entity_cache["疾病"].add(disease_name)

        _merge_node(
            graph,
            "疾病",
            disease_name,
            疾病简介=_first(data, "desc", "疾病简介"),
            疾病病因=_first(data, "cause", "疾病病因"),
            预防措施=_first(data, "prevent", "预防措施"),
            治疗周期=_first(data, "cure_lasttime", "治疗周期"),
            治愈概率=_first(data, "cured_prob", "治愈概率"),
            疾病易感人群=_first(data, "easy_get", "疾病易感人群"),
        )
        result.diseases += 1

        relation_specs = [
            (("common_drug", "所需药品", "药品"), "药品", "疾病使用药品"),
            (("recommand_drug", "推荐药品"), "药品", "疾病使用药品"),
            (("do_eat", "宜吃食物"), "食物", "疾病宜吃食物"),
            (("recommand_eat", "推荐食物"), "食物", "疾病宜吃食物"),
            (("not_eat", "忌吃食物"), "食物", "疾病忌吃食物"),
            (("check", "检查项目"), "检查项目", "疾病所需检查"),
            (("symptom", "疾病症状", "症状"), "疾病症状", "疾病的症状"),
            (("cure_way", "治疗方法"), "治疗方法", "治疗的方法"),
            (("acompany", "并发疾病"), "疾病", "疾病并发疾病"),
        ]
        for fields, tail_label, relation in relation_specs:
            values: list[str] = []
            for field in fields:
                values.extend(_as_list(data.get(field)))
            for item in values:
                _merge_relation(graph, "疾病", disease_name, relation, tail_label, item)
                entity_cache[tail_label].add(item)
                result.entities += 1
                result.relationships += 1

        departments = _as_list(_first(data, "cure_department", "category", "所属科目", "科目"))
        if departments:
            department = departments[-1]
            _merge_relation(graph, "疾病", disease_name, "疾病所属科目", "科目", department)
            entity_cache["科目"].add(department)
            result.entities += 1
            result.relationships += 1

        for detail in _as_list(_first(data, "drug_detail", "药品详情")):
            parts = [part.strip() for part in detail.split(",")]
            if len(parts) != 2:
                continue
            drug, producer = parts
            _merge_relation(graph, "药品商", producer, "生产", "药品", drug)
            entity_cache["药品"].add(drug)
            entity_cache["药品商"].add(producer)
            result.entities += 2
            result.relationships += 1
    for label, values in entity_cache.items():
        _append_entities(label, sorted(values))
    return result


def import_kg_file_to_neo4j(graph, file_path: str | Path) -> KGImportResult:
    return import_records_to_neo4j(graph, load_kg_records(file_path))


def create_kg_import_job(filename: str, file_path: str | Path, imported_by: str) -> int | None:
    """记录一次管理员 KG 导入任务开始。"""
    try:
        init_db()
        db = SessionLocal()
        try:
            job = KGImportJob(
                filename=filename,
                file_path=str(file_path),
                imported_by=imported_by,
                status="running",
            )
            db.add(job)
            db.commit()
            return job.id
        finally:
            db.close()
    except Exception:
        return None


def finish_kg_import_job(job_id: int | None, result: KGImportResult) -> None:
    """把 KG 导入任务标记为成功。"""
    if not job_id:
        return
    try:
        init_db()
        db = SessionLocal()
        try:
            job = db.query(KGImportJob).filter(KGImportJob.id == job_id).first()
            if not job:
                return
            job.status = "completed"
            job.diseases = result.diseases
            job.entities = result.entities
            job.relationships = result.relationships
            job.skipped = result.skipped
            job.updated_at = datetime.utcnow()
            db.commit()
        finally:
            db.close()
    except Exception:
        return


def fail_kg_import_job(job_id: int | None, error_message: str) -> None:
    """把 KG 导入任务标记为失败。"""
    if not job_id:
        return
    try:
        init_db()
        db = SessionLocal()
        try:
            job = db.query(KGImportJob).filter(KGImportJob.id == job_id).first()
            if not job:
                return
            job.status = "failed"
            job.error_message = error_message[:2000]
            job.updated_at = datetime.utcnow()
            db.commit()
        finally:
            db.close()
    except Exception:
        return


def list_kg_import_jobs(limit: int = 20) -> list[dict]:
    """返回最近的管理员 KG 导入记录。"""
    init_db()
    db = SessionLocal()
    try:
        jobs = (
            db.query(KGImportJob)
            .order_by(KGImportJob.updated_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "文件名": job.filename,
                "导入人": job.imported_by,
                "状态": job.status,
                "疾病": job.diseases,
                "实体": job.entities,
                "关系": job.relationships,
                "跳过": job.skipped,
                "错误": job.error_message,
                "时间": job.updated_at.strftime("%Y-%m-%d %H:%M:%S"),
            }
            for job in jobs
        ]
    finally:
        db.close()
