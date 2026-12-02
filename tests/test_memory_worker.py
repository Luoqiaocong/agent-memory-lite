from types import SimpleNamespace
from typing import Any

import pytest

from agent_memory_lite.ai.memory_worker import (
    CandidateFacts,
    MemoryAction,
    MemoryDecisions,
    build_memory_graph,
)
from agent_memory_lite.schema import ExtractedFact
from agent_memory_lite.service import MemoryService


def fake_llm(responses: dict[type, Any]) -> Any:
    """用 SimpleNamespace 模拟支持 with_structured_output().invoke() 的最小假模型"""
    return SimpleNamespace(
        with_structured_output=lambda schema: SimpleNamespace(
            invoke=lambda _msgs: responses[schema]
        )
    )


@pytest.fixture
def service(tmp_path):
    """构造独立临时 SQLite 记忆服务，结束时释放引擎连接句柄"""
    db_url = f"sqlite:///{(tmp_path / 'worker_test.db').as_posix()}"
    svc = MemoryService(db_url=db_url)
    yield svc
    svc.repo.engine.dispose()


def _run_graph(service: MemoryService, llm: Any, dialogue: str) -> None:
    graph = build_memory_graph(service, llm=llm)
    graph.invoke(
        {
            "user_id": "user_101",
            "dialogue": dialogue,
            "candidates": [],
            "recalled_facts": {},
            "actions": [],
        }
    )


def test_memory_graph_skips_when_no_candidates(service: MemoryService):
    # 只提供 Phase 1 结果；若误入 Phase 2 会因缺少 MemoryDecisions 直接 KeyError 失败
    llm = fake_llm({CandidateFacts: CandidateFacts(facts=[])})
    _run_graph(service, llm, "你好呀")
    assert service.recall_facts("user_101") == []


def test_memory_graph_upsert_delete_by_id_and_noop(service: MemoryService):
    service.save_facts(
        "user_101",
        [
            ExtractedFact(fact_key="location", fact_value="杭州"),
            ExtractedFact(fact_key="preference", fact_value="黑咖啡"),
            ExtractedFact(fact_key="preference", fact_value="旅游"),
        ],
    )
    coffee_id = next(
        f.id for f in service.recall_facts("user_101") if f.fact_value == "黑咖啡"
    )

    llm = fake_llm(
        {
            CandidateFacts: CandidateFacts(facts=["搬到上海", "新学Rust", "戒掉黑咖啡", "旅游"]),
            MemoryDecisions: MemoryDecisions(
                actions=[
                    MemoryAction(action="UPSERT", fact_key="location", fact_value="上海"),
                    MemoryAction(action="UPSERT", fact_key="skill", fact_value="Rust"),
                    # 故意用简写 "咖啡"，验证会靠 replace_id 反查召回原值 "黑咖啡" 删除
                    MemoryAction(
                        action="DELETE",
                        fact_key="preference",
                        fact_value="咖啡",
                        replace_id=coffee_id,
                    ),
                    MemoryAction(action="NOOP", fact_key="preference", fact_value="旅游"),
                ]
            ),
        }
    )
    _run_graph(service, llm, "搬到上海了，新学Rust，把黑咖啡戒了，依然喜欢旅游")

    active = {f.fact_value: f for f in service.recall_facts("user_101")}
    assert set(active.keys()) == {"上海", "Rust", "旅游"}
    assert active["上海"].previous_value == "杭州"
