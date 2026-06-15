"""文档解析与三级分块。

参考 SuperMew：

* L1/L2 是父级分块，后续用于 Auto-merging 或引用展示；
* L3 是叶子分块，写入 Milvus 做向量检索；
* 每个 chunk 都带有 ``chunk_id``、``parent_chunk_id``、``root_chunk_id`` 等元数据。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader, UnstructuredExcelLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentLoader:
    """文档解析和三级分块服务。"""

    IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100) -> None:
        level_1_size = max(2000, chunk_size * 3)
        level_1_overlap = max(400, chunk_overlap * 3)
        level_2_size = max(1000, chunk_size * 2)
        level_2_overlap = max(200, chunk_overlap * 2)
        level_3_size = max(600, chunk_size)
        level_3_overlap = max(100, chunk_overlap)

        separators = ["\n\n", "。", "！", "？", "\n", "，", "、", " ", ""]
        self._splitter_level_1 = RecursiveCharacterTextSplitter(
            chunk_size=level_1_size,
            chunk_overlap=level_1_overlap,
            add_start_index=True,
            separators=separators,
        )
        self._splitter_level_2 = RecursiveCharacterTextSplitter(
            chunk_size=level_2_size,
            chunk_overlap=level_2_overlap,
            add_start_index=True,
            separators=separators,
        )
        self._splitter_level_3 = RecursiveCharacterTextSplitter(
            chunk_size=level_3_size,
            chunk_overlap=level_3_overlap,
            add_start_index=True,
            separators=separators,
        )

    @staticmethod
    def _build_chunk_id(filename: str, page_number: int, level: int, index: int) -> str:
        return f"{filename}::p{page_number}::l{level}::{index}"

    def _split_page_to_three_levels(
        self,
        text: str,
        base_doc: Dict,
        page_global_chunk_idx: int,
    ) -> List[Dict]:
        if not text:
            return []

        chunks: List[Dict] = []
        page_number = int(base_doc.get("page_number", 0))
        filename = base_doc["filename"]

        level_1_docs = self._splitter_level_1.create_documents([text], [base_doc])
        level_1_counter = 0
        level_2_counter = 0
        level_3_counter = 0

        for level_1_doc in level_1_docs:
            level_1_text = (level_1_doc.page_content or "").strip()
            if not level_1_text:
                continue
            level_1_id = self._build_chunk_id(filename, page_number, 1, level_1_counter)
            level_1_counter += 1

            chunks.append({
                **base_doc,
                "text": level_1_text,
                "chunk_id": level_1_id,
                "parent_chunk_id": "",
                "root_chunk_id": level_1_id,
                "chunk_level": 1,
                "chunk_idx": page_global_chunk_idx,
            })
            page_global_chunk_idx += 1

            level_2_docs = self._splitter_level_2.create_documents([level_1_text], [base_doc])
            for level_2_doc in level_2_docs:
                level_2_text = (level_2_doc.page_content or "").strip()
                if not level_2_text:
                    continue
                level_2_id = self._build_chunk_id(filename, page_number, 2, level_2_counter)
                level_2_counter += 1

                chunks.append({
                    **base_doc,
                    "text": level_2_text,
                    "chunk_id": level_2_id,
                    "parent_chunk_id": level_1_id,
                    "root_chunk_id": level_1_id,
                    "chunk_level": 2,
                    "chunk_idx": page_global_chunk_idx,
                })
                page_global_chunk_idx += 1

                level_3_docs = self._splitter_level_3.create_documents([level_2_text], [base_doc])
                for level_3_doc in level_3_docs:
                    level_3_text = (level_3_doc.page_content or "").strip()
                    if not level_3_text:
                        continue
                    level_3_id = self._build_chunk_id(filename, page_number, 3, level_3_counter)
                    level_3_counter += 1
                    chunks.append({
                        **base_doc,
                        "text": level_3_text,
                        "chunk_id": level_3_id,
                        "parent_chunk_id": level_2_id,
                        "root_chunk_id": level_1_id,
                        "chunk_level": 3,
                        "chunk_idx": page_global_chunk_idx,
                    })
                    page_global_chunk_idx += 1

        return chunks

    def _load_from_langchain_docs(
        self,
        raw_docs: list[Document],
        file_path: str,
        filename: str,
        doc_type: str,
    ) -> list[dict]:
        documents: list[dict] = []
        page_global_chunk_idx = 0
        for doc in raw_docs:
            meta = doc.metadata or {}
            page_num = meta.get("page", 0) or 0
            try:
                page_num = int(page_num)
            except (TypeError, ValueError):
                page_num = 0
            base_doc = {
                "filename": filename,
                "file_path": file_path,
                "file_type": doc_type,
                "page_number": page_num,
            }
            page_chunks = self._split_page_to_three_levels(
                text=(doc.page_content or "").strip(),
                base_doc=base_doc,
                page_global_chunk_idx=page_global_chunk_idx,
            )
            page_global_chunk_idx += len(page_chunks)
            documents.extend(page_chunks)
        return documents

    def _load_image_document(self, file_path: str, filename: str) -> list[dict]:
        """把图片文件转成可索引文本。

        OCR 是可选能力：如果运行环境安装了 pytesseract，则提取图片中文字；
        否则仍保存图片并索引基础说明，避免图片上传因缺少 OCR 依赖直接失败。
        """
        width = 0
        height = 0
        ocr_text = ""
        try:
            from PIL import Image

            with Image.open(file_path) as image:
                width, height = image.size
                try:
                    import pytesseract

                    ocr_text = (pytesseract.image_to_string(image, lang="chi_sim+eng") or "").strip()
                except Exception:
                    ocr_text = ""
        except Exception as exc:
            raise ValueError(f"图片文件无法读取或格式不受支持: {filename}") from exc

        if ocr_text:
            text = (
                f"图片文件：{filename}\n"
                f"图片尺寸：{width}x{height}\n"
                f"OCR识别文本：\n{ocr_text}"
            )
        else:
            text = (
                f"图片文件：{filename}\n"
                f"图片尺寸：{width}x{height}\n"
                "当前环境未配置可用 OCR，未提取图片中的文字内容。"
                "如果图片是医学报告、检查单或化验单，请补充文字描述或配置 OCR 后重新上传。"
            )

        base_doc = {
            "filename": filename,
            "file_path": file_path,
            "file_type": "Image",
            "page_number": 0,
        }
        return self._split_page_to_three_levels(
            text=text,
            base_doc=base_doc,
            page_global_chunk_idx=0,
        )

    def load_document(self, file_path: str, filename: str | None = None) -> list[dict]:
        filename = filename or Path(file_path).name
        file_lower = filename.lower()

        if file_lower.endswith(".pdf"):
            doc_type = "PDF"
            loader = PyPDFLoader(file_path)
        elif file_lower.endswith((".docx", ".doc")):
            doc_type = "Word"
            loader = Docx2txtLoader(file_path)
        elif file_lower.endswith((".xlsx", ".xls")):
            doc_type = "Excel"
            loader = UnstructuredExcelLoader(file_path)
        elif file_lower.endswith((".txt", ".md")):
            doc_type = "Text"
            loader = TextLoader(file_path, encoding="utf-8")
        elif file_lower.endswith(self.IMAGE_SUFFIXES):
            return self._load_image_document(file_path, filename)
        else:
            raise ValueError(f"不支持的文件类型: {filename}")

        raw_docs = loader.load()
        return self._load_from_langchain_docs(raw_docs, file_path, filename, doc_type)

    def load_documents_from_folder(self, folder_path: str) -> list[dict]:
        all_documents: list[dict] = []
        for filename in os.listdir(folder_path):
            file_lower = filename.lower()
            if not file_lower.endswith((
                ".pdf",
                ".docx",
                ".doc",
                ".xlsx",
                ".xls",
                ".txt",
                ".md",
                *self.IMAGE_SUFFIXES,
            )):
                continue
            file_path = os.path.join(folder_path, filename)
            all_documents.extend(self.load_document(file_path, filename))
        return all_documents
