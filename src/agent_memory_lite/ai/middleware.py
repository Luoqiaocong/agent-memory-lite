from dataclasses import dataclass

from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.messages import HumanMessage

from agent_memory_lite.service import MemoryService


@dataclass
class MemoryContext:
    """Agent 运行时上下文：传递 user_id 等身份信息，不混入会话状态存档"""

    user_id: str


def build_memory_middleware(service: MemoryService):
    """构建动态提示词中间件，每次模型调用前自动注入最新长期记忆"""

    @dynamic_prompt
    def inject_memory_prompt(request: ModelRequest[MemoryContext]) -> str:
        ctx = request.runtime.context if request.runtime else None
        user_id = ctx.user_id if ctx else None
        query = next(
            (m.text for m in reversed(request.messages) if isinstance(m, HumanMessage)),
            None,
        )
        memory_context = service.build_memory_context(user_id, query=query) if user_id else ""
        if memory_context:
            memory_context += (
                "\n\n请在回答时自然运用以上背景信息，但不要刻意生硬地说出‘根据我的记忆数据库…’"
            )
        parts = [p for p in (request.system_prompt, memory_context) if p]
        return "\n\n".join(parts)

    return inject_memory_prompt
