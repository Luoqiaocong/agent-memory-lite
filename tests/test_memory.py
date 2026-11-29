from types import SimpleNamespace
from typing import Any, cast

import pytest
from langchain.agents.middleware import ModelRequest

from agent_memory_lite.ai.middleware import MemoryContext, build_memory_middleware
from agent_memory_lite.ai.tools import build_memory_tools
from agent_memory_lite.schema import ExtractedFact
from agent_memory_lite.service import MemoryService


@pytest.fixture
def service(tmp_path):
    """为每个测试构造独立的临时 SQLite 记忆服务，并在结束后释放连接句柄"""
    db_url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    svc = MemoryService(db_url=db_url)
    yield svc
    svc.repo.engine.dispose()


def test_empty_memory(service: MemoryService):
    assert service.build_memory_context("user_101") == ""


def test_save_facts_and_hit_count(service: MemoryService):
    assert (
        service.save_facts(
            "user_101",
            [ExtractedFact(fact_key="preference", fact_value="basketball")],
        )
        == "ok"
    )
    fact = service.recall_facts("user_101")[0]
    assert fact.fact_key == "preference"
    assert fact.fact_value == "basketball"
    assert fact.user_id == "user_101"

    service.save_facts(
        "user_101",
        [ExtractedFact(fact_key="preference", fact_value="basketball")],
    )
    fact = service.recall_facts("user_101")[0]
    assert fact.hit_count == 2
    assert fact.previous_value is None


def test_scalar_overwrite(service: MemoryService):
    service.save_facts("user_101", [ExtractedFact(fact_key="location", fact_value="北京")])
    service.save_facts("user_101", [ExtractedFact(fact_key="location", fact_value="杭州")])
    # 仓储层每次用完即关闭 Session，先前查出的旧 Fact 只是离线快照；需重新查询验证库内最新状态
    facts = service.recall_facts("user_101")

    assert len(facts) == 1
    assert facts[0].fact_value == "杭州"
    assert facts[0].previous_value == "北京"


def test_replace_fact_by_id(service: MemoryService):
    service.save_facts("user_101", [ExtractedFact(fact_key="preference", fact_value="篮球")])
    old_id = service.recall_facts("user_101")[0].id
    assert old_id is not None
    assert f"preference:篮球({old_id})" in service.build_memory_context("user_101")

    service.save_facts(
        "user_101",
        [ExtractedFact(fact_key="preference", fact_value="跑步", replace_id=old_id)],
    )
    facts = service.recall_facts("user_101")

    assert len(facts) == 1
    assert facts[0].fact_value == "跑步"
    assert facts[0].previous_value == "篮球"


def test_forget_fact(service: MemoryService):
    service.save_facts("user_101", [ExtractedFact(fact_key="preference", fact_value="篮球")])

    assert service.forget_fact("user_101", "preference", "篮球") == "ok"
    assert service.recall_facts("user_101") == []
    assert service.forget_fact("user_101", "preference", "篮球") == "not found"


def test_multi_value_and_user_isolation(service: MemoryService):
    service.save_facts(
        "user_101",
        [
            ExtractedFact(fact_key="preference", fact_value="篮球"),
            ExtractedFact(fact_key="preference", fact_value="旅游"),
        ],
    )
    service.save_facts("user_102", [ExtractedFact(fact_key="location", fact_value="杭州")])

    basketball_id = next(
        f.id for f in service.recall_facts("user_101") if f.fact_value == "篮球"
    )
    assert basketball_id is not None

    service.save_facts(
        "user_101",
        [ExtractedFact(fact_key="preference", fact_value="跑步", replace_id=basketball_id)],
    )

    user1_values = {f.fact_value for f in service.recall_facts("user_101")}
    user2_values = [f.fact_value for f in service.recall_facts("user_102")]
    assert user1_values == {"跑步", "旅游"}
    assert user2_values == ["杭州"]


def test_memory_tools(service: MemoryService):
    tools = {t.name: t for t in build_memory_tools(service)}
    recall_memory = tools["recall_memory"]
    save_memory = tools["save_memory"]
    forget_memory = tools["forget_memory"]

    assert recall_memory.invoke({"user_id": "user_101"}) == "not found"

    res = save_memory.invoke(
        {
            "user_id": "user_101",
            "facts": [{"fact_key": "preference", "fact_value": "黑咖啡"}],
        }
    )
    assert res == "ok"

    memory_context = recall_memory.invoke({"user_id": "user_101"})
    assert "preference:黑咖啡(" in memory_context

    assert (
        forget_memory.invoke(
            {"user_id": "user_101", "fact_key": "preference", "fact_value": "黑咖啡"}
        )
        == "ok"
    )
    assert recall_memory.invoke({"user_id": "user_101"}) == "not found"


def test_memory_middleware(service: MemoryService):
    middleware = build_memory_middleware(service)

    def run_middleware(context: MemoryContext | None) -> str | None:
        captured: dict[str, str | None] = {}
        req = ModelRequest(
            model=cast(Any, None),
            messages=[],
            system_prompt="你是私人助手",
            runtime=cast(Any, SimpleNamespace(context=context)),
        )
        middleware.wrap_model_call(
            req,
            lambda new_req: cast(Any, captured.update({"prompt": new_req.system_prompt}) or "ok"),
        )
        return captured["prompt"]

    assert run_middleware(None) == "你是私人助手"
    assert run_middleware(MemoryContext(user_id="user_101")) == "你是私人助手"

    service.save_facts("user_101", [ExtractedFact(fact_key="location", fact_value="杭州")])
    injected = run_middleware(MemoryContext(user_id="user_101"))
    assert injected is not None
    assert injected.startswith("你是私人助手\n\n[已知用户长期记忆]")
    assert "location:杭州(" in injected


def test_fact_history(service: MemoryService):
    tools = {t.name: t for t in build_memory_tools(service)}
    get_history = tools["get_memory_history"]

    assert get_history.invoke({"user_id": "user_101", "fact_key": "allergy"}) == "not found"

    for city in ("北京", "杭州", "上海"):
        service.save_facts("user_101", [ExtractedFact(fact_key="location", fact_value=city)])

    history = get_history.invoke({"user_id": "user_101", "fact_key": "location"})
    assert "当前生效记忆：\n- location:上海" in history
    assert "历史记录：" in history
    assert "- location:杭州" in history
    assert "- location:北京" in history
    assert history.index("杭州") < history.index("北京")

    assert service.forget_fact("user_101", "location", "上海") == "ok"
    after_forget = service.get_fact_history("user_101", "location")
    assert "当前生效记忆" not in after_forget
    assert "- location:上海" in after_forget


def test_semantic_search(service: MemoryService):
    vecs = {
        "preference:拿铁": [1.0, 0.0],
        "skill:Python": [0.0, 1.0],
        "想喝咖啡": [1.0, 0.0],
        "写请假条": [-1.0, 0.0],
    }
    service.embedder = lambda texts: [vecs[t] for t in texts]

    service.save_facts(
        "user_101",
        [
            ExtractedFact(fact_key="preference", fact_value="拿铁"),
            ExtractedFact(fact_key="skill", fact_value="Python"),
        ],
    )

    memory_context = service.build_memory_context("user_101", query="想喝咖啡")
    assert "拿铁(" in memory_context
    assert "Python" not in memory_context
    assert service.build_memory_context("user_101", query="写请假条") == ""

    recall_memory = {t.name: t for t in build_memory_tools(service)}["recall_memory"]
    assert "拿铁(" in recall_memory.invoke({"user_id": "user_101", "query": "想喝咖啡"})
    assert recall_memory.invoke({"user_id": "user_101", "query": "写请假条"}) == "not found"
