"""
向量检索模块
用通义千问text-embedding-v3模型为归类决定建向量索引
实现关键词+向量混合检索

【当前状态：未接入主流程（死路径）——2026-10-14 标注】
- 唯一生产调用点是 hs_classifier.search_classification_decisions() 中
  「关键词检索为空」的兜底分支，且该分支受 MIN_DECISION_VECTOR_SIM 限制；
- hybrid_search_decisions() 在整个仓库中无调用者。
- 已知缺陷（体检 §1 实测）：
  ① 1420 条预裁定的 description 100% 为 "商品名称：" + product_name 模板串，
     decision_basis 仅文号+税号两个槽位变化（长度恒 59），
     因此 embedder 实际只看到「商品名 + 常量模板」；
  ② 同 product_name 的向量平均余弦 0.9934，不同 product_name 的对几乎不可能达到该值
     （≥0.9684 的占比 0.0013%）→ 语义检索退化为标题匹配；
  ③ 只有在具备 DASHSCOPE_API_KEY 时才能生成 query 向量，离线环境下兜底必然为空。
- 若要真正启用混合检索，必须先补齐预裁定的商品描述（见体检 P2-1/P2-3），
  并同时受 hs_classifier 的相关性下限约束。
"""
import json
import os
import numpy as np
import dashscope
from dashscope import TextEmbedding

_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data")
_DECISIONS_PATH = os.path.join(_DATA_PATH, "classification_decisions.json")
_INDEX_PATH = os.path.join(_DATA_PATH, "decision_vectors.npz")

# 向量兜底的最低余弦相似度（保守值；需在具备 embedding API 的环境用真实 query 向量复标定）
MIN_DECISION_VECTOR_SIM = 0.70

# 全局缓存
_vectors = None
_decisions = None
_decision_ids = None


def _get_api_key():
    """从环境变量 / 用户目录密钥库 / 项目 .env 依次获取 API key"""
    key = os.environ.get("DASHSCOPE_API_KEY", "")
    if key:
        return key
    candidates = [
        os.path.expanduser(r"C:\Users\kjds\.dsh\secrets\guandun.env"),
        os.path.join(os.path.dirname(__file__), "..", "..", ".env"),
    ]
    for env_path in candidates:
        if not os.path.exists(env_path):
            continue
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("DASHSCOPE_API_KEY="):
                    got = line.strip().split("=", 1)[1].strip().strip('"').strip("'")
                    if got:
                        return got
    return ""

def _embed_texts(texts: list[str]) -> np.ndarray:
    """调用通义embedding API生成向量"""
    api_key = _get_api_key()
    if not api_key:
        raise ValueError("未配置DASHSCOPE_API_KEY")
    dashscope.api_key = api_key

    # 批量处理，每次最多10条（API限制）
    all_vectors = []
    batch_size = 10
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = TextEmbedding.call(
            model=dashscope.TextEmbedding.Models.text_embedding_v3,
            input=batch,
            dimension=1024
        )
        if resp.status_code == 200:
            batch_vectors = [item["embedding"] for item in resp.output["embeddings"]]
            all_vectors.extend(batch_vectors)
        else:
            raise Exception(f"Embedding API失败: {resp.code} - {resp.message}")
    return np.array(all_vectors, dtype=np.float32)


def _build_index():
    """构建归类决定向量索引并缓存"""
    global _vectors, _decisions, _decision_ids

    with open(_DECISIONS_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    _decisions = raw.get("decisions", raw)  # 兼容两种格式

    # 检查缓存是否存在（支持.npz和.json两种格式）
    json_index_path = _INDEX_PATH.replace(".npz", ".json")
    if os.path.exists(_INDEX_PATH):
        try:
            cached = np.load(_INDEX_PATH, allow_pickle=True)
            if len(cached["vectors"]) == len(_decisions):
                _vectors = cached["vectors"]
                _decision_ids = list(cached["ids"])
                print(f"[向量检索] 加载缓存索引: {len(_vectors)}条")
                return
        except Exception as e:
            print(f"[向量检索] 加载npz索引失败: {e}")
    elif os.path.exists(json_index_path):
        try:
            with open(json_index_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            _vectors = np.array(cached["vectors"], dtype=np.float32)
            _decision_ids = cached["ids"]
            print(f"[向量检索] 加载JSON索引: {len(_vectors)}条")
            return
        except Exception as e:
            print(f"[向量检索] 加载JSON索引失败: {e}")

    # 尝试构建索引（需要DASHSCOPE_API_KEY）
    api_key = _get_api_key()
    if not api_key:
        print("[向量检索] 未配置DASHSCOPE_API_KEY，跳过向量索引构建，使用纯关键词检索")
        _vectors = np.array([])  # 标记为不可用
        return

    try:
        # 构建文本：商品名称 + 商品描述 + 归类依据
        texts = []
        _decision_ids = []
        for d in _decisions:
            if not isinstance(d, dict):
                continue
            text = f"{d.get('product_name', '')} {d.get('description', '')} {d.get('decision_basis', '')}"
            texts.append(text.strip())
            _decision_ids.append(d.get("decision_id", ""))

        print(f"[向量检索] 正在构建索引: {len(texts)}条...")
        _vectors = _embed_texts(texts)

        # 缓存到文件
        np.savez(_INDEX_PATH, vectors=_vectors, ids=np.array(_decision_ids))
        print(f"[向量检索] 索引构建完成，已缓存")
    except Exception as e:
        print(f"[向量检索] 索引构建失败: {e}，使用纯关键词检索")
        _vectors = np.array([])  # 标记为不可用


def _cosine_similarity(query_vec: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """计算余弦相似度"""
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-8)
    vec_norms = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8)
    return np.dot(vec_norms, query_norm)


def vector_search_decisions(query: str, top_k: int = 5) -> list:
    """
    向量检索归类决定
    返回按相似度排序的决定列表
    """
    if _vectors is None:
        _build_index()

    # 向量搜索不可用时返回空列表
    if _vectors is None or len(_vectors) == 0:
        return []

    try:
        # 生成查询向量
        query_vec = _embed_texts([query])[0]

        # 计算相似度
        scores = _cosine_similarity(query_vec, _vectors)

        # 取top-k
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            d = _decisions[idx]
            results.append({
                "decision_id": d.get("decision_id", ""),
                "product_name": d.get("product_name", ""),
                "description": d.get("description", ""),
                "hs_code": d.get("hs_code", ""),
                "decision_basis": d.get("decision_basis", ""),
                "year": int(d.get("year", 0)),
                "vector_score": round(float(scores[idx]), 4),
            })
        return results
    except Exception as e:
        print(f"[向量检索] 查询失败: {e}")
        return []


def hybrid_search_decisions(query: str, keyword_results: list, top_k: int = 5) -> list:
    """
    混合检索：关键词结果 + 向量重排序

    【注意】本函数当前无任何调用者（未接入主流程）。
    如要接通，必须同时施加相关性下限：
      - 关键词侧：hs_classifier.MIN_DECISION_MATCH_SCORE + _is_relevant_decision_match
      - 向量侧：MIN_DECISION_VECTOR_SIM
    否则会把 1420 条模板记录的标题匹配当成"先例"喂给模型。
    """
    if _vectors is None:
        _build_index()

    # 如果关键词结果已经足够多（>=3），直接用关键词结果
    if len(keyword_results) >= 3:
        return keyword_results

    # 否则用向量检索补充
    vector_results = vector_search_decisions(query, top_k=top_k)

    # 合并去重（按编号）
    seen_ids = set()
    merged = []

    # 关键词结果优先
    for r in keyword_results:
        rid = r.get("编号", "")
        if rid and rid not in seen_ids:
            seen_ids.add(rid)
            merged.append(r)

    # 向量结果补充
    for r in vector_results:
        rid = r.get("编号", "")
        if rid and rid not in seen_ids:
            seen_ids.add(rid)
            # 标记为向量检索
            r["_source"] = "vector"
            merged.append(r)

    return merged[:top_k]


if __name__ == "__main__":
    # 自测
    print("测试向量检索...")
    results = vector_search_decisions("不锈钢保温杯")
    for r in results:
        print(f"  [{r['vector_score']}] {r['decision_id']}: {r['product_name']} → {r['hs_code']}")
