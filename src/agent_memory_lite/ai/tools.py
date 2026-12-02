"""前台对话 Agent 可用的长期记忆工具定义（当前采用只读按需召回策略）"""

from typing import Callable, List, Optional

from langchain.tools import BaseTool, tool

from agent_memory_lite.schema import ExtractedFact
from agent_memory_lite.service import MemoryService
from agent_memory_lite.types import FactKey


def build_memory_tools(service: MemoryService) -> List[BaseTool]:
    """构造绑定指定 MemoryService 的记忆工具列表（仅暴露只读检索能力）"""
    tools: list[BaseTool] = []

    def register(func: Callable) -> BaseTool:
        """将普通函数包装为 LangChain BaseTool 并注册到工具列表"""
        wrapped_tool = tool(func)
        tools.append(wrapped_tool)
        return wrapped_tool

    @register
    def recall_memory(user_id: str, query: Optional[str] = None) -> str:
        """检索或查看用户的长期记忆

        Args:
            user_id: 用户唯一标识
            query: 结合当前对话意图提取的检索短语（如"饮食偏好和过敏忌口"）；
                   仅在需要查看全部记忆时留空不传
        Returns:
            格式化后的用户长期记忆文本；无匹配记录时返回 "not found"
        """
        memory_context = service.build_memory_context(user_id, query=query)
        return memory_context if memory_context else "not found"

    # ------------------------------------------------------------------
    # 架构说明（读写分离）：
    # 写入（save_memory）与遗忘（forget_memory）已从前台 Agent 工具集摘除，
    # 统一交由对话结束后的后台异步流水线（MemoryWriter -> memory_worker）处理，
    # 以避免阻塞首字输出延迟并防止主模型遗漏写入或误删记忆。
    # ------------------------------------------------------------------

    # @register
    def save_memory(user_id: str, facts: List[ExtractedFact]) -> str:
        """保存可复用且有长期价值的用户记忆"""
        return service.save_facts(user_id, facts)

    # @register
    def forget_memory(user_id: str, fact_key: FactKey, fact_value: str) -> str:
        """软删除指定的单条有效记忆"""
        return service.forget_fact(user_id, fact_key, fact_value)

    @register
    def get_memory_history(user_id: str, fact_key: FactKey) -> str:
        """按时间倒序获取某类长期记忆的完整变更历史（含已停用旧记录）

        Args:
            user_id: 用户唯一标识
            fact_key: 需要追溯历史的事实类别键（如 location、job、preference 等）
        Returns:
            包含当前生效记录与过往历史轨迹的文本；无记录时返回 "not found"
        """
        return service.get_fact_history(user_id, fact_key)

    return tools
