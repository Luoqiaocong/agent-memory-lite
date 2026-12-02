import time

from langgraph.graph import END, START, StateGraph
from types import SimpleNamespace
from agent_memory_lite.ai.memory_writer import MemoryWriter
    
graph = SimpleNamespace(invoke = lambda _:time.sleep(1),)


def test_memory_writer():
    
    writer = MemoryWriter(graph)

    start_ts = time.perf_counter()
    writer.submit("u1", "第一轮")
    writer.submit("u1", "第二轮")
    print("主线程还在运行")
    writer.stop()
    assert int(time.perf_counter() - start_ts) == 1
    
