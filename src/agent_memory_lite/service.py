import json
from collections import defaultdict
from typing import Callable, List, Optional

from .db import MemoryDB
from .repo import FactRepository
from .schema import ExtractedFact, Fact, FactKey
from .utils import cosine_similarity, logger

SCALAR_KEYS = {"location", "name", "job"}


class MemoryService:
    """长期记忆业务服务层：负责向量化编排、语义召回与上下文组装"""

    def __init__(self, db_url: Optional[str] = None, embedder: Optional[Callable] = None):
        self.embedder = embedder
        self.repo = FactRepository(MemoryDB(db_url=db_url))

    def save_facts(self, user_id: str, facts: List[ExtractedFact]) -> str:
        """生成文本向量并批量写入或替换用户长期记忆"""
        # 空输入直接早返回，避免无意义地调用远程 Embedding 接口与开启数据库事务
        if not facts:
            return "ok"
        
        
        embeddings = (
            self.embedder([f"{fact.fact_key}:{fact.fact_value}" for fact in facts])
            if self.embedder
            else [None] * len(facts)
        )
        self.repo.save_facts(
            user_id,
            [
                (
                    Fact(
                        **fact.model_dump(exclude={"replace_id"}),  # 排除 replace_id，因为数据库并没有
                        user_id=user_id,
                        embedding=json.dumps(embedding) if embedding is not None else None,
                    ),
                    fact.replace_id,
                )
                for fact, embedding in zip(facts, embeddings)
            ],
            SCALAR_KEYS,
        )
        return "ok"

    def recall_facts(
        self,
        user_id: str,
        limit: int = 200,
        query: Optional[str] = None,
        threshold: float = 0.3,
        top_k: int = 5,
    ) -> List[Fact]:
        """召回用户当前有效事实；传入 query 且配置了 embedder 时按语义相似度降序返回 Top-K"""
        active_facts = self.repo.get_active_facts(user_id, limit)
        
        if not active_facts:
            return []

        # 未配置 embedder 或未传 query 时无需算分与排序，直接返回全量有效记忆
        if not (self.embedder and query):
            return active_facts

        query_embedding = self.embedder([query])[0]

        scored_facts: List[tuple[float, Fact]] = []
        fallback_facts: List[Fact] = []
        for fact in active_facts:
            if fact.embedding and query_embedding is not None:
                fact_embedding = json.loads(fact.embedding)
                similarity = cosine_similarity(fact_embedding, query_embedding)
                logger.debug(
                    "query={!r} | {}:{} | sim={}",
                    query,
                    fact.fact_key,
                    fact.fact_value,
                    similarity,
                )
                if similarity >= threshold:
                    scored_facts.append((similarity, fact))
            else:
                # 有意保留未生成向量的历史/降级记忆作兜底，避免语义检索时被静默漏掉
                fallback_facts.append(fact)

        scored_facts.sort(key=lambda item: item[0], reverse=True)
        return [fact for _, fact in scored_facts[:top_k]] + fallback_facts

    def build_memory_context(
        self,
        user_id: str,
        limit: int = 200,
        query: Optional[str] = None,
    ) -> str:
        """按事实键分组组装可注入对话上下文或工具返回的长期记忆文本"""
        facts = self.recall_facts(user_id, limit, query=query)
        if not facts:
            return ""

        grouped = defaultdict(list)
        for fact in facts:
            value = f"{fact.fact_value}({fact.id})"
            if fact.previous_value:
                value += f"|之前:{fact.previous_value}"
            grouped[fact.fact_key].append(value)

        body = "\n".join(f"{key}:{'、'.join(values)}" for key, values in grouped.items())
        return f"[已知用户长期记忆]\n{body}"

    def forget_fact(self, user_id: str, fact_key: FactKey, fact_value: str) -> str:
        """按键值软删除指定有效记忆"""
        return "ok" if self.repo.deactivate_fact(user_id, fact_key, fact_value) else "not found"

    def get_fact_history(self, user_id: str, fact_key: FactKey, limit: int = 10) -> str:
        """查询指定事实键的当前有效记录与已变更历史轨迹"""
        facts = self.repo.get_fact_history(user_id, fact_key, limit)
        if not facts:
            return "not found"
        active_facts = [fact for fact in facts if fact.is_active]
        inactive_facts = [fact for fact in facts if not fact.is_active]

        sections = []
        if active_facts:
            sections.append(
                "当前生效记忆：\n" + "\n".join(f"- {f.fact_key}:{f.fact_value}" for f in active_facts)
            )
        if inactive_facts:
            sections.append(
                "历史记录：\n" + "\n".join(f"- {f.fact_key}:{f.fact_value}" for f in inactive_facts)
            )
        return "\n\n".join(sections)
