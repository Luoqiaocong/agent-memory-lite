import json
from collections import defaultdict
from typing import Callable, List, Optional

from .db import MemoryDB
from .repo import FactRepository
from .schema import ExtractedFact, Fact, FactKey
from .utils import cosine_similarity, logger

SINGLE_VALUE_KEYS = {"location", "name", "job"}


class MemoryService:
    """长期记忆业务服务层：负责向量化编排、语义召回与提示词组装"""

    def __init__(self, db_url: Optional[str] = None, embedder: Optional[Callable] = None):
        self.embedder = embedder
        self.repo = FactRepository(MemoryDB(db_url=db_url))

    def record_fact(self, user_id: str, facts: List[ExtractedFact]) -> str:
        """转换提取结果并批量写入或替换用户长期记忆"""
        embeddings = (
            self.embedder([f"{fact.fact_key}:{fact.fact_value}" for fact in facts])
            if self.embedder
            else [None] * len(facts)  # 这个最终得到的类似 [None,None,None...]
        )
        self.repo.save_facts(
            user_id,
            [
                (
                    Fact(
                        **fact.model_dump(exclude={"replace_id"}), # 排除replace_id，因为数据库并没有
                        user_id=user_id,
                        embedding=json.dumps(emb) if emb is not None else None,
                    ),
                    fact.replace_id,
                )
                for fact, emb in zip(facts, embeddings)
            ],
            SINGLE_VALUE_KEYS,
        )
        return "ok"

    def get_user_facts(
        self,
        user_id: str,
        limit: int = 200,
        query: Optional[str] = None,
        threshold: float = 0.3,
        top_k: int = 5,
    ) -> List[Fact]:
        """查询用户当前有效事实；传入 query 且配置了 embedder 时按语义相似度降序召回 Top-K"""
        active_facts = self.repo.get_active_facts(user_id, limit)
        query_emb = self.embedder([query])[0] if (self.embedder and query) else None

        tmp_facts = []
        facts = []
        for fact in active_facts:
            if fact.embedding and query_emb is not None:
                fact_emb = json.loads(fact.embedding)
                sim = cosine_similarity(fact_emb, query_emb)
                logger.debug("query={!r} | {}:{} | sim={}", query, fact.fact_key, fact.fact_value, sim)
                if sim >= threshold:
                    tmp_facts.append((sim, fact))
            else:
                facts.append(fact)

        tmp_facts.sort(key=lambda x: x[0], reverse=True)
        return [x[1] for x in tmp_facts[:top_k]] + facts

    def build_memory_prompt(
        self,
        user_id: str,
        limit: int = 200,
        query: Optional[str] = None,
    ) -> str:
        """按事实键分组组装可注入对话上下文或工具返回的长期记忆提示词"""
        facts = self.get_user_facts(user_id, limit, query=query)
        if not facts:
            return ""

        grouped = defaultdict(list)  # 值是列表，当键不存在的时候，默认创建一个空列表
        
        for fact in facts:
            value = f"{fact.fact_value}({fact.id})"
            if fact.previous_value:
                value += f"|之前:{fact.previous_value}"
            grouped[fact.fact_key].append(value)

        if not grouped:
            return ""

        body = "\n".join(f"{key}:{'、'.join(values)}" for key, values in grouped.items())
        return (
            f"[已知用户长期记忆]\n{body}\n\n"
            "请在回答时自然运用以上背景信息，但不要刻意生硬地说出‘根据我的记忆数据库…"
        )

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
