import os
import streamlit as st
import ner_model as ner
import pickle
from transformers import BertTokenizer
import torch
import py2neo
import random
import re
import logging
from typing import Dict, List, Tuple

from config import settings
from chat_storage import chat_storage
from logging_setup import setup_logging
from kg_client import (
    KGClient,
    build_attribute_prompt,
    build_relation_prompt,
)
from intent_router import execute_intents
import llm_client
from document_admin import (
    ALLOWED_DOCUMENT_SUFFIXES,
    delete_indexed_document,
    index_uploaded_document,
    list_indexed_documents,
    save_uploaded_document,
)
from kg_ingestion import (
    SUPPORTED_KG_SUFFIXES,
    create_kg_import_job,
    fail_kg_import_job,
    finish_kg_import_job,
    import_kg_file_to_neo4j,
    list_kg_import_jobs,
    save_uploaded_kg_file,
)
from qa_pipeline import build_qa_prompt

setup_logging()
logger = logging.getLogger(__name__)


def render_doc_references(references: list[dict]) -> None:
    """显示给用户看的文档引用来源。"""
    if not references:
        return
    with st.expander("参考资料", expanded=False):
        for ref in references:
            index = ref.get("index", "")
            filename = ref.get("filename", "未知文档")
            page = ref.get("page_number", 0)
            score = ref.get("score", 0)
            level = ref.get("chunk_level", 0)
            merge_note = ""
            if ref.get("auto_merged"):
                merge_note = f"，合并层级 {ref.get('merge_level', '')}"
            st.markdown(
                f"**[{index}] {filename}**  \n"
                f"页码：{page}，相关度：{score}，分块：L{level}{merge_note}"
            )
            snippet = ref.get("snippet", "")
            if snippet:
                st.caption(snippet)


def render_user_avatar(is_admin: bool, username: str) -> None:
    """在侧边栏渲染用户首字母头像。"""
    letter = "A" if is_admin else (username[:1] or "U").upper()
    colors = (
        ("#7c3aed", "#2563eb")
        if is_admin
        else ("#0f766e", "#16a34a")
    )
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:12px; margin:4px 0 14px;">
            <div style="
                width:64px;
                height:64px;
                border-radius:50%;
                background:linear-gradient(135deg, {colors[0]}, {colors[1]});
                color:white;
                display:flex;
                align-items:center;
                justify-content:center;
                font-size:30px;
                font-weight:700;
                letter-spacing:0;
                box-shadow:0 8px 18px rgba(15, 23, 42, 0.18);
            ">{letter}</div>
            <div>
                <div style="font-size:14px; font-weight:700; color:#111827;">{username}</div>
                <div style="font-size:12px; color:#6b7280;">{'管理员' if is_admin else '普通用户'}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )



@st.cache_resource
def load_model(cache_model: str):
    """加载 NER 推理所需的全部资源（被 streamlit 缓存）。

    返回 ``(glm_tokenizer, glm_model, bert_tokenizer, bert_model, idx2tag, rule, tfidf_r, device)``，
    其中 ``glm_*`` 已废弃返回 ``None``，仅为保持原签名不破坏调用方。
    """
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    # ChatGLM 路径已废弃；保留 None 占位避免下游解包错误
    glm_model = None
    glm_tokenizer = None
    # 加载 Bert 模型
    with open(os.path.join(settings.TMP_DIR, 'tag2idx.npy'), 'rb') as f:
        tag2idx = pickle.load(f)
    idx2tag = list(tag2idx)
    rule = ner.rule_find()
    tfidf_r = ner.tfidf_alignment()
    model_name = settings.NER_MODEL_NAME
    bert_tokenizer = BertTokenizer.from_pretrained(model_name)
    bert_model = ner.Bert_Model(model_name, hidden_size=128, tag_num=len(tag2idx), bi=True)
    bert_model.load_state_dict(torch.load(
        os.path.join(settings.MODEL_DIR, f'{cache_model}.pt'),
        map_location=device,
    ))
    bert_model = bert_model.to(device)
    bert_model.eval()
    return glm_tokenizer, glm_model, bert_tokenizer, bert_model, idx2tag, rule, tfidf_r, device



def Intent_Recognition(query: str) -> str:
    """调用 LLM 做意图识别，返回 LLM 原始文本输出。

    :param query: 用户问题
    :return: LLM 输出文本，期望包含「查询XX」格式的意图标签列表，由
             :func:`intent_router.execute_intents` 解析。
    """
    prompt = f"""
阅读下列提示，回答问题（问题在输入的最后）:
当你试图识别用户问题中的查询意图时，你需要仔细分析问题，并在16个预定义的查询类别中一一进行判断。对于每一个类别，思考用户的问题是否含有与该类别对应的意图。如果判断用户的问题符合某个特定类别，就将该类别加入到输出列表中。这样的方法要求你对每一个可能的查询意图进行系统性的考虑和评估，确保没有遗漏任何一个可能的分类。

**查询类别**
- "查询疾病简介"
- "查询疾病病因"
- "查询疾病预防措施"
- "查询疾病治疗周期"
- "查询治愈概率"
- "查询疾病易感人群"
- "查询疾病所需药品"
- "查询疾病宜吃食物"
- "查询疾病忌吃食物"
- "查询疾病所需检查项目"
- "查询疾病所属科目"
- "查询疾病的症状"
- "查询疾病的治疗方法"
- "查询疾病的并发疾病"
- "查询药品的生产商"

在处理用户的问题时，请按照以下步骤操作：
- 仔细阅读用户的问题。
- 对照上述查询类别列表，依次考虑每个类别是否与用户问题相关。
- 如果用户问题明确或隐含地包含了某个类别的查询意图，请将该类别的描述添加到输出列表中。
- 确保最终的输出列表包含了所有与用户问题相关的类别描述。

以下是一些含有隐晦性意图的例子，每个例子都采用了输入和输出格式，并包含了对你进行思维链形成的提示：
**示例1：**
输入："睡眠不好，这是为什么？"
输出：["查询疾病简介","查询疾病病因"]  # 这个问题隐含地询问了睡眠不好的病因
**示例2：**
输入："感冒了，怎么办才好？"
输出：["查询疾病简介","查询疾病所需药品", "查询疾病的治疗方法"]  # 用户可能既想知道应该吃哪些药品，也想了解治疗方法
**示例3：**
输入："跑步后膝盖痛，需要吃点什么？"
输出：["查询疾病简介","查询疾病宜吃食物", "查询疾病所需药品"]  # 这个问题可能既询问宜吃的食物，也可能在询问所需药品
**示例4：**
输入："我怎样才能避免冬天的流感和感冒？"
输出：["查询疾病简介","查询疾病预防措施"]  # 询问的是预防措施，但因为提到了两种疾病，这里隐含的是对共同预防措施的询问
**示例5：**
输入："头疼是什么原因，应该怎么办？"
输出：["查询疾病简介","查询疾病病因", "查询疾病的治疗方法"]  # 用户询问的是头疼的病因和治疗方法
**示例6：**
输入："如何知道自己是不是有艾滋病？"
输出：["查询疾病简介","查询疾病所需检查项目","查询疾病病因"]  # 用户想知道自己是不是有艾滋病，一定一定要进行相关检查，这是根本性的！其次是查看疾病的病因，看看自己的行为是不是和病因重合。
**示例7：**
输入："我该怎么知道我自己是否得了21三体综合症呢？"
输出：["查询疾病简介","查询疾病所需检查项目","查询疾病病因"]  # 用户想知道自己是不是有21三体综合症，一定一定要进行相关检查(比如染色体)，这是根本性的！其次是查看疾病的病因。
**示例8：**
输入："感冒了，怎么办？"
输出：["查询疾病简介","查询疾病的治疗方法","查询疾病所需药品","查询疾病所需检查项目","查询疾病宜吃食物"]  # 问怎么办，首选治疗方法。然后是要给用户推荐一些药，最后让他检查一下身体。同时，也推荐一下食物。
**示例9：**
输入："癌症会引发其他疾病吗？"
输出：["查询疾病简介","查询疾病的并发疾病","查询疾病简介"]  # 显然，用户问的是疾病并发疾病，随后可以给用户科普一下癌症简介。
**示例10：**
输入："葡萄糖浆的生产者是谁？葡萄糖浆是谁生产的？"
输出：["查询药品的生产商"]  # 显然，用户想要问药品的生产商
通过上述例子，我们希望你能够形成一套系统的思考过程，以准确识别出用户问题中的所有可能查询意图。请仔细分析用户的问题，考虑到其可能的多重含义，确保输出反映了所有相关的查询意图。

**注意：**
- 你的所有输出，都必须在这个范围内上述**查询类别**范围内，不可创造新的名词与类别！
- 参考上述5个示例：在输出查询意图对应的列表之后，请紧跟着用"#"号开始的注释，简短地解释为什么选择这些意图选项。注释应当直接跟在列表后面，形成一条连续的输出。
- 你的输出的类别数量不应该超过5，如果确实有很多个，请你输出最有可能的5个！同时，你的解释不宜过长，但是得富有条理性。

现在，你已经知道如何解决问题了，请你解决下面这个问题并将结果输出！
问题输入："{query}"
输出的时候请确保输出内容都在**查询类别**中出现过。确保输出类别个数**不要超过5个**！确保你的解释和合乎逻辑的！注意，如果用户询问了有关疾病的问题，一般都要先介绍一下疾病，也就是有"查询疾病简介"这个需求。
再次检查你的输出都包含在**查询类别**:"查询疾病简介"、"查询疾病病因"、"查询疾病预防措施"、"查询疾病治疗周期"、"查询治愈概率"、"查询疾病易感人群"、"查询疾病所需药品"、"查询疾病宜吃食物"、"查询疾病忌吃食物"、"查询疾病所需检查项目"、"查询疾病所属科目"、"查询疾病的症状"、"查询疾病的治疗方法"、"查询疾病的并发疾病"、"查询药品的生产商"。
"""
    rec_result = llm_client.generate(prompt)
    logger.debug('意图识别结果: %s', rec_result)
    return rec_result


def add_shuxing_prompt(entity, shuxing, client):
    """[转发] 查询疾病属性并生成 ``<提示>...</提示>`` 文本。

    历史接口保留：第三个参数 ``client`` 既可以是 ``py2neo.Graph``，也可以是
    :class:`kg_client.KGClient`。统一委托给 :class:`KGClient` 实现。
    """
    kg = client if isinstance(client, KGClient) else KGClient(client)
    value = kg.get_disease_attribute(entity, shuxing)
    return build_attribute_prompt(entity, shuxing, value)


def add_lianxi_prompt(entity, lianxi, target, client):
    """[转发] 查询疾病关系并生成 ``<提示>...</提示>`` 文本。"""
    kg = client if isinstance(client, KGClient) else KGClient(client)
    items = kg.get_related_entities(entity, lianxi, target)
    return build_relation_prompt(entity, lianxi, items)
def generate_prompt(
    response: str,
    query: str,
    client,
    bert_model,
    bert_tokenizer,
    rule,
    tfidf_r,
    device,
    idx2tag,
) -> Tuple[str, str, Dict[str, str]]:
    """根据 LLM 意图识别输出与 NER 抽取结果，组装最终送给 LLM 的 prompt。

    :return: ``(prompt, intents_str, entities)``；``intents_str`` 是「、」拼接的中文意图名。
    """
    entities = ner.get_ner_result(bert_model, bert_tokenizer, query, rule, tfidf_r, device, idx2tag)
    # 统一封装为 KGClient（若调用方已传入 KGClient 则直接复用）
    kg = client if isinstance(client, KGClient) else KGClient(client)
    yitu: List[str] = []
    prompt = "<指令>你是一个医疗问答机器人，你需要根据给定的提示回答用户的问题。请注意，你的全部回答必须完全基于给定的提示，不可自由发挥。如果根据提示无法给出答案，立刻回答“根据已知信息无法回答该问题”。</指令>"
    prompt +="<指令>请你仅针对医疗类问题提供简洁和专业的回答。如果问题不是医疗相关的，你一定要回答“我只能回答医疗相关的问题。”，以明确告知你的回答限制。</指令>"
    if '疾病症状' in entities and  '疾病' not in entities:
        # 修复：原 client.run(...).data()[0] 在空结果时 IndexError
        res = kg.get_diseases_by_symptom(entities['疾病症状'])
        if len(res)>0:
            entities['疾病'] = random.choice(res)
            all_en = "、".join(res)
            prompt+=f"<提示>用户有{entities['疾病症状']}的情况，知识库推测其可能是得了{all_en}。请注意这只是一个推测，你需要明确告知用户这一点。</提示>"
    pre_len = len(prompt)
    # 用表驱动的意图路由替换原本 16 个重复 if 块；
    # intent_router 内部已修复「治疗周期 vs 治疗方法」子串误匹配 bug。
    intent_prompt, intent_names = execute_intents(response, entities, kg)
    prompt += intent_prompt
    yitu.extend(intent_names)
    if pre_len==len(prompt) :
        prompt += f"<提示>提示：知识库异常，没有相关信息！请你直接回答“根据已知信息无法回答该问题”！</提示>"
    prompt += f"<用户问题>{query}</用户问题>"
    prompt += f"<注意>现在你已经知道给定的“<提示></提示>”和“<用户问题></用户问题>”了,你要极其认真的判断提示里是否有用户问题所需的信息，如果没有相关信息，你必须直接回答“根据已知信息无法回答该问题”。</注意>"

    prompt += f"<注意>你一定要再次检查你的回答是否完全基于“<提示></提示>”的内容，不可产生提示之外的答案！换而言之，你的任务是根据用户的问题，将“<提示></提示>”整理成有条理、有逻辑的语句。你起到的作用仅仅是整合提示的功能，你一定不可以利用自身已经存在的知识进行回答，你必须从提示中找到问题的答案！</注意>"
    prompt += f"<注意>你必须充分的利用提示中的知识，不可将提示中的任何信息遗漏，你必须做到对提示信息的充分整合。你回答的任何一句话必须在提示中有所体现！如果根据提示无法给出答案，你必须回答“根据已知信息无法回答该问题”。<注意>"
    
    
    logger.debug('prompt: %s', prompt)
    return prompt,"、".join(yitu),entities



def ans_stream(prompt):
    """[已弃用] 旧版 ChatGLM 流式回答接口。

    项目当前通过 ``llm_client.chat_stream(...)`` 在 ``main()`` 内直接流式输出，
    已不再依赖 ChatGLM；此函数仅作为历史占位保留为空实现，避免外部潜在引用
    报错。如需恢复 ChatGLM 流式回答，请实现一个接受 (model, tokenizer, prompt) 的版本。
    """
    raise NotImplementedError(
        "ans_stream 已弃用，请使用 main() 中的 llm_client.chat_stream 流式调用"
    )



def main(is_admin: bool, usname: str) -> None:
    """Streamlit 主界面入口；由 ``login.py`` 在用户登录成功后调用。"""
    cache_model = settings.NER_CHECKPOINT
    st.title(f"医疗智能问答机器人")
    storage_key = f"chat_storage_loaded_{usname}"
    session_ids_key = f"chat_session_ids_{usname}"
    stored_sessions = []
    if not st.session_state.get(storage_key):
        stored_sessions = chat_storage.list_sessions(usname, is_admin=is_admin)
        if stored_sessions:
            st.session_state.chat_windows = [
                chat_storage.load_messages(usname, item["session_id"], is_admin=is_admin)
                for item in stored_sessions
            ]
            st.session_state.messages = st.session_state.chat_windows
            st.session_state[session_ids_key] = [item["session_id"] for item in stored_sessions]
        st.session_state[storage_key] = True

    with st.sidebar:
        render_user_avatar(is_admin, usname)

        st.caption(
            f"""<p align="left">欢迎您，{'管理员' if is_admin else '用户'}{usname}！当前版本：{1.0}</p>""",
            unsafe_allow_html=True,
        )

        if 'chat_windows' not in st.session_state:
            session_id = chat_storage.create_session(usname, is_admin=is_admin)
            st.session_state.chat_windows = [[]]
            st.session_state.messages = st.session_state.chat_windows
            st.session_state[session_ids_key] = [session_id]
        if session_ids_key not in st.session_state:
            st.session_state[session_ids_key] = [
                chat_storage.create_session(usname, is_admin=is_admin)
                for _ in st.session_state.chat_windows
            ]

        if st.button('新建对话窗口'):
            session_id = chat_storage.create_session(usname, is_admin=is_admin)
            st.session_state.chat_windows.append([])
            st.session_state[session_ids_key].append(session_id)

        window_options = [f"对话窗口 {i + 1}" for i in range(len(st.session_state.chat_windows))]
        selected_window = st.selectbox('请选择对话窗口:', window_options)
        active_window_index = int(selected_window.split()[1]) - 1
        active_session_id = st.session_state[session_ids_key][active_window_index]

        st.caption(
            f"LLM：云端优先，失败后降级到本地 {settings.OLLAMA_FALLBACK_MODEL}"
        )
        session_count = len(st.session_state.get(session_ids_key, []))
        st.caption(f"历史会话：已持久化 {session_count} 个窗口")

        show_ent = show_int = show_prompt = show_doc = show_rag_trace = show_query_route = False
        if is_admin:
            show_ent = st.sidebar.checkbox("显示实体识别结果")
            show_int = st.sidebar.checkbox("显示意图识别结果")
            show_prompt = st.sidebar.checkbox("显示查询的知识库信息")
            show_doc = st.sidebar.checkbox("显示文档检索结果")
            show_rag_trace = st.sidebar.checkbox("显示 RAG Pipeline")
            show_query_route = st.sidebar.checkbox("显示 Query Router")
            if st.button('修改知识图谱'):
            # 显示一个链接，用户可以点击这个链接在新标签页中打开百度
                st.markdown('[点击这里修改知识图谱](http://127.0.0.1:7474/)', unsafe_allow_html=True)

            with st.expander("知识图谱导入"):
                uploaded_kg = st.file_uploader(
                    "上传 KG JSON",
                    type=[suffix.lstrip(".") for suffix in sorted(SUPPORTED_KG_SUFFIXES)],
                    key="admin_kg_upload",
                )
                if uploaded_kg is not None:
                    st.caption(f"待导入：{uploaded_kg.name}")
                    if st.button("导入知识图谱", key="import_uploaded_kg"):
                        job_id = None
                        try:
                            with st.spinner("正在校验 JSON 并写入 Neo4j 知识图谱..."):
                                saved_path = save_uploaded_kg_file(uploaded_kg, uploaded_kg.name)
                                job_id = create_kg_import_job(uploaded_kg.name, saved_path, usname)
                                kg_graph = py2neo.Graph(
                                    settings.NEO4J_URL,
                                    user=settings.NEO4J_USER,
                                    password=settings.NEO4J_PASSWORD,
                                    name=settings.NEO4J_DBNAME,
                                )
                                import_result = import_kg_file_to_neo4j(kg_graph, saved_path)
                                finish_kg_import_job(job_id, import_result)
                            st.success(
                                "知识图谱导入完成："
                                f"疾病 {import_result.diseases} 个，"
                                f"实体 {import_result.entities} 个，"
                                f"关系 {import_result.relationships} 条"
                            )
                        except Exception as exc:
                            fail_kg_import_job(job_id, str(exc))
                            logger.exception("知识图谱导入失败")
                            st.error(f"知识图谱导入失败：{exc}")
                try:
                    kg_jobs = list_kg_import_jobs()
                    if kg_jobs:
                        st.caption("最近导入记录")
                        st.dataframe(kg_jobs, use_container_width=True, hide_index=True)
                    else:
                        st.caption("还没有知识图谱导入记录。")
                except Exception as exc:
                    logger.exception("读取知识图谱导入记录失败")
                    st.warning(f"暂时无法读取导入记录：{exc}")
        else:
            with st.expander("我的文档"):
                uploaded_doc = st.file_uploader(
                    "上传个人文档",
                    type=[suffix.lstrip(".") for suffix in sorted(ALLOWED_DOCUMENT_SUFFIXES)],
                    key="user_document_upload",
                )
                if uploaded_doc is not None:
                    st.caption(f"待上传：{uploaded_doc.name}")
                    if st.button("保存到我的文档", key="index_user_uploaded_document"):
                        try:
                            with st.spinner("正在解析文档、切块、向量化并写入 Milvus..."):
                                saved_path = save_uploaded_document(
                                    uploaded_doc,
                                    uploaded_doc.name,
                                    username=usname,
                                    visibility="private",
                                    session_id=active_session_id,
                                )
                                index_result = index_uploaded_document(
                                    saved_path,
                                    usname,
                                    visibility="private",
                                    original_filename=uploaded_doc.name,
                                    session_id=active_session_id,
                                )
                            st.success(
                                "个人文档索引完成："
                                f"{index_result['original_filename']}，"
                                f"L3 可检索分块 {index_result['leaf_chunks']} 个"
                            )
                        except Exception as exc:
                            logger.exception("个人文档上传或索引失败")
                            st.error(f"文档处理失败：{exc}")

                try:
                    documents = list_indexed_documents(
                        username=usname,
                        visibility="private",
                        session_id=active_session_id,
                    )
                    if documents:
                        visible_documents = [
                            {key: value for key, value in row.items() if key != "内部文件名"}
                            for row in documents
                        ]
                        st.dataframe(visible_documents, use_container_width=True, hide_index=True)
                        document_options = {
                            f"{row['文件名']}（{row['更新时间']}）": row["内部文件名"]
                            for row in documents
                        }
                        selected_document = st.selectbox(
                            "选择要删除的个人文档",
                            list(document_options.keys()),
                            key="delete_user_document_select",
                        )
                        if st.button("删除选中文档", key="delete_user_document"):
                            try:
                                with st.spinner("正在删除文档记录、向量和本地文件..."):
                                    delete_result = delete_indexed_document(
                                        document_options[selected_document],
                                        username=usname,
                                        session_id=active_session_id,
                                    )
                                st.success(
                                    "已删除个人文档："
                                    f"{delete_result['display_name']}，"
                                    f"移除分块 {delete_result['removed_chunks']} 个"
                                )
                                st.rerun()
                            except Exception as exc:
                                logger.exception("删除个人文档失败")
                                st.error(f"删除失败：{exc}")
                    else:
                        st.caption("还没有上传过个人文档。")
                except Exception as exc:
                    logger.exception("读取个人文档列表失败")
                    st.warning(f"暂时无法读取个人文档列表：{exc}")



        if st.button("返回登录"):
            st.session_state.logged_in = False
            st.session_state.admin = False
            st.rerun()

    glm_tokenizer, glm_model, bert_tokenizer, bert_model, idx2tag, rule, tfidf_r, device = load_model(cache_model)
    graph = py2neo.Graph(
        settings.NEO4J_URL,
        user=settings.NEO4J_USER,
        password=settings.NEO4J_PASSWORD,
        name=settings.NEO4J_DBNAME,
    )
    client = KGClient(graph)

    current_messages = st.session_state.messages[active_window_index]
    active_session_id = st.session_state[session_ids_key][active_window_index]
    if not current_messages:
        current_messages.append({
            "role": "assistant",
            "content": "您好，我是医疗智能问答助手。您可以描述症状、疾病、用药或检查相关问题，我会结合知识库信息为您整理参考答案。",
        })

    for message in current_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_doc_references(message.get("doc_references", []))
                if show_ent:
                    with st.expander("实体识别结果"):
                        st.write(message.get("ent", ""))
                if show_int:
                    with st.expander("意图识别结果"):
                        st.write(message.get("yitu", ""))
                if show_prompt:
                    with st.expander("点击显示知识库信息"):
                        st.write(message.get("prompt", ""))
                if show_doc:
                    with st.expander("点击显示文档检索结果"):
                        st.write(message.get("doc_prompt", ""))
                if show_rag_trace:
                    with st.expander("点击显示 RAG Pipeline"):
                        st.json(message.get("rag_trace", {}))
                if show_query_route:
                    with st.expander("点击显示 Query Router"):
                        st.json(message.get("query_route", {}))

    if query := st.chat_input("Ask me anything!", key=f"chat_input_{active_window_index}"):
        current_messages.append({"role": "user", "content": query})
        chat_storage.append_message(
            usname,
            active_session_id,
            "user",
            query,
            metadata={},
            is_admin=is_admin,
        )
        with st.chat_message("user"):
            st.markdown(query)

        response_placeholder = st.empty()
        response_placeholder.text("正在进行意图识别...")

        query = current_messages[-1]["content"]
        response = Intent_Recognition(query)
        response_placeholder.empty()

        qa_result = build_qa_prompt(
            response,
            query,
            client,
            bert_model,
            bert_tokenizer,
            rule,
            tfidf_r,
            device,
            idx2tag,
            username=usname,
            include_private_docs=True,
            session_id=active_session_id,
        )
        prompt = qa_result.prompt
        yitu = qa_result.intents
        entities = qa_result.entities

        if qa_result.direct_answer:
            last = qa_result.direct_answer
            response_placeholder.markdown(last)
        else:
            last = ""
            for chunk in llm_client.chat_stream(prompt):
                last += chunk
                response_placeholder.markdown(last)
        response_placeholder.markdown("")

        knowledge = re.findall(r'<提示>(.*?)</提示>', prompt)
        zhishiku_content = "\n".join([f"提示{idx + 1}, {kn}" for idx, kn in enumerate(knowledge) if len(kn) >= 3])
        with st.chat_message("assistant"):
            st.markdown(last)
            render_doc_references(qa_result.doc_references)
            if show_ent:
                with st.expander("实体识别结果"):
                    st.write(str(entities))
            if show_int:
                with st.expander("意图识别结果"):
                    st.write(yitu)
            if show_prompt:
                
                
                with st.expander("点击显示知识库信息"):
                    st.write(zhishiku_content)
            if show_doc:
                with st.expander("点击显示文档检索结果"):
                    st.write(qa_result.doc_knowledge)
            if show_rag_trace:
                with st.expander("点击显示 RAG Pipeline"):
                    st.json(qa_result.rag_trace)
            if show_query_route:
                with st.expander("点击显示 Query Router"):
                    st.json(qa_result.query_route)
        current_messages.append({
            "role": "assistant",
            "content": last,
            "yitu": yitu,
            "prompt": zhishiku_content,
            "doc_prompt": qa_result.doc_knowledge,
            "doc_references": qa_result.doc_references,
            "rag_trace": qa_result.rag_trace,
            "query_route": qa_result.query_route,
            "ent": str(entities),
        })
        chat_storage.append_message(
            usname,
            active_session_id,
            "assistant",
            last,
            metadata={
                "yitu": yitu,
                "prompt": zhishiku_content,
                "doc_prompt": qa_result.doc_knowledge,
                "doc_references": qa_result.doc_references,
                "rag_trace": qa_result.rag_trace,
                "query_route": qa_result.query_route,
                "ent": str(entities),
            },
            is_admin=is_admin,
        )


    st.session_state.messages[active_window_index] = current_messages
