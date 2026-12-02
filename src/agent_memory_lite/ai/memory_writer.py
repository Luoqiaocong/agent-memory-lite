from concurrent.futures import ThreadPoolExecutor
from typing import Any

from agent_memory_lite.utils import logger


class MemoryWriter:
    """长期记忆后台异步写入器（基于线程池的发后即忘调度器）"""

    def __init__(self, graph: Any, max_workers: int = 2) -> None:
        """初始化后台线程池并绑定编译后的记忆处理流水线图

        Args:
            graph: 已编译的 LangGraph 记忆流水线实例（需支持 .invoke）
            max_workers: 后台工作线程数上限，默认 2
        """
        self._stopping = False
        self._graph = graph
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    def submit(self, user_id: str, dialogue: str) -> None:
        """非阻塞投递单轮对话文本至后台队列，主对话线程零等待"""
        # 停机阶段或空对话直接丢弃，避免无效唤醒后台流水线
        if self._stopping or not dialogue.strip():
            return
        self._executor.submit(self._run, user_id, dialogue)

    def _run(self, user_id: str, dialogue: str) -> None:
        """在工作线程中执行三段式记忆提取流水线，并隔离所有后台异常"""
        try:
            self._graph.invoke(
                {
                    "user_id": user_id,
                    "dialogue": dialogue,
                    "candidates": [],
                    "recalled_facts": {},
                    "actions": [],
                }
            )
        except Exception:
            # 故障隔离：后台模型抽风或入库报错仅记录日志，绝不影响前台主对话
            logger.exception("[memory] 后台提炼失败 user={}", user_id)

    def stop(self) -> None:
        """拒绝新任务并阻塞等待已入队的记忆任务全部落库后再退出"""
        self._stopping = True
        self._executor.shutdown(wait=True)