from typing import Any, Literal, Optional, TypedDict, cast

from langchain.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from sqlmodel import Field, SQLModel

from agent_memory_lite.schema import ExtractedFact, Fact
from agent_memory_lite.service import MemoryService
from agent_memory_lite.types import FactKey
from agent_memory_lite.utils import logger
from .agent import init_model

EXTRACT_SYSTEM_PROMPT = """你是一个长期记忆信息抽取器。请阅读给定的对话片段，仅提取其中值得长期记住的【用户个人事实】或【明确变更/放弃意图】。

【需要提取的内容】
1. 用户的稳定属性与长期事实：姓名/称呼、常驻城市、职业/岗位、长期偏好（饮食/运动/习惯等）、过敏与忌口、掌握的技能。
2. 明确的状态变更、纠正或放弃行为（例如“我搬到上海了”、“我把黑咖啡戒了”、“我不吃辣了”、“其实我不是程序员”）。

【不要提取的内容】
- 日常寒暄、礼貌用语、纯客观知识问答（如“你好”、“谢谢”、“帮我写段代码”）。
- 临时情绪或一次性状态（如“今天好累”、“刚才在等公交”）。
- 助手单方面给出的建议或猜测（只提取用户自己确认的信息）。

【输出要求】
- 将多件事拆分成简短、独立的原子句子（例如“喜欢旅游和跑步”拆成“喜欢旅游”、“喜欢跑步”；“戒掉黑咖啡改喝乌龙茶”拆成“不再喝黑咖啡”、“喜欢乌龙茶”）。
- 若存在放弃或否定旧偏好的表达，请保留明确的否定词（如“不再…”、“戒掉…”、“不过敏了”），以便下游做删除裁决。
- 若本轮对话没有任何值得长期记录的新信息或变更，必须返回空列表 `facts: []`。"""

DECIDE_SYSTEM_PROMPT = """你是一个严谨的长期记忆账本管理员。你会收到用户的【已有记忆】（格式为 `- fact_key:fact_value(id)`）和【本轮候选】，请逐条比对并输出最终的记忆操作清单 `actions`。

【允许使用的 fact_key 白名单（仅限这 6 类）】
- `name`（单值）：姓名或称呼
- `location`（单值）：常驻城市或居住地
- `job`（单值）：职业、岗位或身份
- `preference`（多值）：长期偏好、兴趣、饮食习惯
- `allergy`（多值）：过敏源或明确忌口
- `skill`（多值）：掌握的技术、语言或技能

【动作（action）裁决规则】
1. `UPSERT`（新增或替换）：
   - 全新事实：设 `action="UPSERT"`，`replace_id=None`。
   - 替换/纠正已有【多值】记忆（如已有 `preference:黑咖啡(3)`，候选为“改喝乌龙茶”或“戒掉黑咖啡改喝乌龙茶”）：设 `action="UPSERT"`，并在 `replace_id` 填入被替换旧记录括号中的数字 `id`（即 `3`）。
   - 更新【单值】记忆（`name` / `location` / `job`）：设 `action="UPSERT"`（若看到对应旧记录可填其 `id` 到 `replace_id`，不填系统也会自动覆盖同键旧值）。
   - `fact_value` 必须提炼为极简原子值（如 `"上海"` 而非 `"搬到上海"`；`"乌龙茶"` 而非 `"喜欢乌龙茶"`）。

2. `DELETE`（彻底遗忘）：
   - 仅当用户明确放弃、戒除或否认某条【已有记忆】，且没有新值替代时使用（如“戒掉黑咖啡了”、“不再跑步了”）。
   - **强制约束**：执行 `DELETE` 时，**必须**从【已有记忆】中找到对应的旧记录，把括号中的数字 `id` 填入 `replace_id`（例如 `preference:黑咖啡(3)` → `replace_id=3`），并尽量原样保留该旧记录的 `fact_key` 与 `fact_value`；如果【已有记忆】中根本找不到对应记录，严禁凭空编造 `DELETE`，请改为 `NOOP` 或省略。

3. `NOOP`（无需操作）：
   - 候选信息已被【已有记忆】完整覆盖且无任何变更，或候选内容不属于以上 6 类白名单、无长期记忆价值时，输出 `NOOP`（或直接返回空列表 `actions: []`）。"""


class CandidateFacts(SQLModel):
    """Phase 1 输出：从本轮对话中提取的候选事实"""

    facts: list[str] = Field(
        default_factory=list,
        description="抽出的原子化候选事实或变更/放弃意图列表；无有效信息时返回空列表",
    )


class MemoryAction(SQLModel):
    """Phase 2 单条裁决动作"""

    action: Literal["UPSERT", "DELETE", "NOOP"] = Field(
        description="UPSERT=新增或替换旧记忆，DELETE=彻底删除已有记忆，NOOP=无需改动"
    )
    fact_key: FactKey = Field(description="必须在白名单内的事实类别键")
    fact_value: str = Field(description="极简原子化事实值；DELETE 时尽量与已有记忆保持一致")
    replace_id: Optional[int] = Field(
        default=None,
        description="替换某条已有记忆（UPSERT）或删除某条已有记忆（DELETE）时，填入对应旧记忆括号中的数字 id；纯粹新增或 NOOP 时留空",
    )


class MemoryDecisions(SQLModel):
    """Phase 2 输出：针对候选事实的批量操作清单"""

    actions: list[MemoryAction] = Field(
        default_factory=list,
        description="裁决后的记忆操作列表；全部无需变动时可返回空列表",
    )


class MemoryPipelineState(TypedDict):
    """记忆后台流水线的流转状态（仅存放可序列化数据，不混入 service 等运行依赖）"""

    user_id: str
    dialogue: str
    candidates: list[str]
    recalled_facts: dict[int, Fact]
    actions: list[MemoryAction]


def build_memory_graph(
    service: MemoryService,
    llm: BaseChatModel | None = None,
):
    """构建并编译两阶段长期记忆写入 LangGraph 流水线"""
    base_llm = llm or init_model(temperature=0.0)
    # LangChain 的 with_structured_output 静态返回标注为 dict | BaseModel，
    # 用 cast 显式收窄类型，恢复下游对 .facts / .actions 属性的静态检查与补全
    extract_llm = cast(
        Runnable[Any, CandidateFacts],
        base_llm.with_structured_output(CandidateFacts),
    )
    decide_llm = cast(
        Runnable[Any, MemoryDecisions],
        base_llm.with_structured_output(MemoryDecisions),
    )

    def extract_node(state: MemoryPipelineState):
        """Phase 1：从对话文本抽取出原子化候选事实；无有效内容时直接早退省掉后续开销"""
        extracted = extract_llm.invoke([
            SystemMessage(content=EXTRACT_SYSTEM_PROMPT),
            HumanMessage(content=state["dialogue"]),
        ])

        # 注意：模型无事实可抽时返回 CandidateFacts(facts=[])，对象本身为真，需检查 .facts
        if not extracted or not extracted.facts:
            return Command(goto=END)

        return Command(
            update={"candidates": extracted.facts},
            goto="decide",
        )

    def decide_node(state: MemoryPipelineState):
        """Phase 2：按候选逐条检索相关旧记忆并去重，再交由裁决模型输出操作清单"""
        # 逐条召回再按 id 去重，避免多条不同主题拼接成一句话时互相稀释检索向量
        recalled_by_id: dict[int, Fact] = {}
        for candidate in state["candidates"]:
            for fact in service.recall_facts(state["user_id"], query=candidate, top_k=5):
                if fact.id is not None:
                    recalled_by_id.setdefault(fact.id, fact)

        lines = [f"- {f.fact_key}:{f.fact_value}({f.id})" for f in recalled_by_id.values()]
        existing_memory = "\n".join(lines) if lines else "无"
        candidate_lines = "\n".join(f"- {c}" for c in state["candidates"])
        facts_prompt = f"【已有记忆】\n{existing_memory}\n\n【本轮候选】\n{candidate_lines}"
        logger.debug("触发记忆写入:"+facts_prompt)
        decisions = decide_llm.invoke([
            SystemMessage(content=DECIDE_SYSTEM_PROMPT),
            HumanMessage(content=facts_prompt),
        ])
        actions = decisions.actions if decisions else []
        if not actions:
            return Command(update={"recalled_facts": recalled_by_id, "actions": []}, goto=END)

        return Command(
            update={"recalled_facts": recalled_by_id, "actions": actions},
            goto="apply",
        )

    def apply_node(state: MemoryPipelineState):
        """Phase 3：将裁决动作批量同步到 MemoryService（先批量写入/替换，再精准软删除）"""
        # 将新增与替换合并为一次 save_facts，复用批量向量化与单事务提交
        facts_to_save = [
            ExtractedFact(
                fact_key=item.fact_key,
                fact_value=item.fact_value,
                replace_id=item.replace_id,
            )
            for item in state["actions"]
            if item.action == "UPSERT"
        ]
        if facts_to_save:
            service.save_facts(state["user_id"], facts_to_save)

        # DELETE 优先用 replace_id 从召回缓存反查库内原始键值，避免模型微调措辞导致 forget_fact 匹配失败
        recalled_facts = state.get("recalled_facts", {})
        for item in state["actions"]:
            if item.action != "DELETE":
                continue
            target = (
                recalled_facts.get(item.replace_id)
                if item.replace_id is not None
                else None
            )
            if target is not None:
                service.forget_fact(state["user_id"], target.fact_key, target.fact_value)
            else:
                service.forget_fact(state["user_id"], item.fact_key, item.fact_value)

    # 中间节点均通过 Command(goto=...) 动态跳转，图边只需连接入口与收尾节点
    return (
        StateGraph(MemoryPipelineState)
        .add_node("extract", extract_node)
        .add_node("decide", decide_node)
        .add_node("apply", apply_node)
        .add_edge(START, "extract")
        .add_edge("apply", END)
        .compile()
    )