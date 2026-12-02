import os
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import BaseChatModel, init_chat_model
from langchain.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.typing import ContextT

load_dotenv()


def init_model(
    temperature: float = 0.5,
    thinking: bool = False,
    **kwargs: Any,
) -> BaseChatModel:
    """初始化底层对话模型实例

    Args:
        temperature: 采样温度；前台对话建议 0.5，后台结构化抽取建议 0.0
        thinking: 是否开启深度思考模式（内部自动转换为网关要求的字符串枚举）
        **kwargs: 透传给 init_chat_model 的额外模型参数
    """
    return init_chat_model(
        model="deepseek-v4.1-flash",
        model_provider="openai",
        base_url=os.getenv("OPENCODE_BASE_URL"),
        api_key=os.getenv("OPENCODE_API_KEY"),
        default_headers={"x-opencode-session": str(uuid4())},  # opencode 特有会话请求头
        temperature=temperature,
        # 上游兼容接口的 thinking.type 仅接受 "enabled" / "disabled" 字符串，不接受布尔值
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        **kwargs,
    )


def init_agent(
    system_prompt: str,
    temperature: float = 0.5,
    tools: list[BaseTool] | None = None,
    checkpointer: InMemorySaver | None = None,
    context_schema: type[ContextT] | None = None,
    thinking: bool = False,
    **kwargs: Any,
):
    """创建并装配系统提示词、工具集与短期记忆检查点的对话 Agent"""
    return create_agent(
        model=init_model(temperature, thinking=thinking),
        system_prompt=system_prompt,
        tools=tools or [],
        checkpointer=checkpointer,
        context_schema=context_schema,
        **kwargs,
    )