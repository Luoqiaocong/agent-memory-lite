from typing import Callable, List, Optional

from langchain.tools import BaseTool, tool

from agent_memory_lite.service import MemoryService
from agent_memory_lite.schema import ExtractedFact
from agent_memory_lite.types import FactKey


def build_memory_tools(service: MemoryService) -> List[BaseTool]:
    """构造绑定指定 MemoryService 的记忆管理 LangChain 工具列表"""
    tools: list[BaseTool] = []

    def register(func: Callable) -> BaseTool:
        t = tool(func)
        tools.append(t)
        return t

    @register
    def get_long_memory(user_id: str, query: Optional[str] = None) -> str:
        """
        获取用户的长期记忆
        Args:
            user_id (str): 用户ID
            query (Optional[str]): 结合当前对话意图提取的检索短语（如"饮食偏好和过敏忌口"），用于按语义检索最相关记忆；仅在需要查看全部记忆或核对旧记忆 id 时留空不传
        Returns:
            str: 用户的长期记忆字符串；无匹配记录时返回 "not found"
        """
        memory = service.build_memory_prompt(user_id, query=query)
        return memory if memory else "not found"

    @register
    def upsert_long_memory(user_id: str, facts: List[ExtractedFact]) -> str:
        """
        保存可复用且有长期价值的用户记忆；仅保存本轮对话新出现或发生变更的事实，严禁重复保存历史记忆
        Args:
            user_id (str): 用户ID
            facts (List[ExtractedFact]): 待保存或替换的用户长期记忆列表（替换多值记忆时可传入对应旧记录的 replace_id）
        Returns:
            str: 保存结果（成功返回 "ok"）
        """
        return service.record_fact(user_id, facts)

    @register
    def forget_long_memory(user_id: str, fact_key: FactKey, fact_value: str) -> str:
        """
        当用户明确表示放弃某个爱好、习惯或纠正错误记忆时调用；传入的 fact_value 需与记忆库中一致，若不确定可先调用 get_long_memory 确认
        Args:
            user_id (str): 用户ID
            fact_key (FactKey): 事实键
            fact_value (str): 事实值
        Returns:
            str: 删除结果（成功返回 "ok"，未找到返回 "not found"）
        """
        return service.forget_fact(user_id, fact_key, fact_value)

    @register
    def get_long_memory_history(user_id: str, fact_key: FactKey) -> str:
        """
        按时间倒序获取某类长期记忆的完整变更历史（包含当前生效和已停用/曾替换的旧记录）；仅在用户主动追问过往经历时调用
        Args:
            user_id (str): 用户ID
            fact_key (FactKey): 需要追溯历史的事实键（如 location、job、preference 等）
        Returns:
            str: 包含当前生效记录与过往历史轨迹的文本；无记录时返回 "not found"
        """
        return service.get_fact_history(user_id, fact_key)

    return tools

    
        
        
