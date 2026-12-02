# demo.py
from langchain.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from agent_memory_lite.ai import (
    build_memory_tools,
    embed_texts,
    init_agent,
)
from agent_memory_lite.ai.memory_worker import build_memory_graph
from agent_memory_lite.ai.memory_writer import MemoryWriter
from agent_memory_lite.service import MemoryService
from agent_memory_lite.utils import setup_logging

import warnings
warnings.filterwarnings("ignore")   # 屏蔽 v3 流式协议等实验特性告警


SYSTEM_PROMPT = """你是一个懂用户、有温度的专属私人助手，具备长期记忆能力。
当前对话用户的 user_id 为：user_101（调用任何记忆工具时均需传入此 user_id）。

【记忆使用规范】
1. 记忆检索与读取（recall_memory）：
   - 长期记忆不会每轮自动注入，需由你按需调用 recall_memory 检索。
   - 日常寒暄、纯客观知识/代码问答或仅靠当前上下文即可解决的问题，直接回答，不要无意义地频繁查库。
   - 凡涉及个性化推荐、饮食与过敏忌口安全（如点餐、饮品推荐）、个人背景（城市、职业、习惯）等需要了解用户偏好的请求，先调用 recall_memory(user_id, query=...) 传入简短意图短语（如“饮食偏好和过敏忌口”）按语义检索最相关记忆；若返回 "not found"，按无相关记忆正常交流，切勿编造。
   - 仅当用户明确要求查看全部已记录记忆时，不传 query（留空）调用 recall_memory(user_id) 查看完整列表。

2. 查询历史变更轨迹（get_memory_history）：
   - 常规对话无需调用；仅当用户主动追问过往经历或历史变化（如“我以前都住过哪”、“换过几次工作”、“以前喜欢过什么”）时调用，传入对应的 fact_key（如 location、job、preference 等）查看包含已停用记录在内的完整演变轨迹。

3. 记忆写入与更新机制：
   - 你当前仅具备只读查询能力（recall_memory、get_memory_history），没有写入或删除记忆的工具；所有新事实提取、旧记忆替换与遗忘都会由后台系统在对话后自动完成，无需你手动操作。
   - 当用户在对话中主动说“帮我记住……”“我搬到……了”“我戒掉……了”时，切勿回答“我没有保存/删除记忆的工具”，只需自然地回应、表示已经留意或记下即可。

【回复风格】
- 记忆工具的调用对用户应是自然无感的：不要说“我正在为您查询记忆”或“根据我的数据库记录显示……”。
- 像一位熟悉对方的老朋友一样，将已知背景自然地融入建议与回答中，真诚、简洁、贴心。"""


if __name__ == "__main__":
    setup_logging(debug=True)
    service = MemoryService(embedder=embed_texts)
    graph = build_memory_graph(service)
    writer = MemoryWriter(graph)
    agent = init_agent(
        SYSTEM_PROMPT,
        tools=build_memory_tools(service),
        checkpointer=InMemorySaver(),
    )
    thread_config: RunnableConfig = {"configurable": {"thread_id": "session_1"}}

    while True:
        user_input = input("input：")
        if user_input.strip().lower() == "q":
            writer.stop()
            break
        stream = agent.stream_events(
            {"messages": [HumanMessage(content=user_input)]},
            version="v3",
            config=thread_config,
        )
        assistant_reply = ""
        for event_type, item in stream.interleave("messages", "tool_calls"):
            if event_type == "messages":
                for token in item.text:
                    print(token, end="", flush=True)
                if item.output:
                    assistant_reply = item.output.text
            elif event_type == "tool_calls":
                print(f"\n👉 Tool call: {item.tool_name}({item.input})")
                for delta in item.output_deltas:
                    print(delta, end="", flush=True)
                if item.error:
                    print(f"\n❌ Tool error: {item.error}\n")
                else:
                    print(f"\n✅ Tool result: {item.output}\n")
        writer.submit("user_101", "[用户输入]：" + user_input + "\n\n[助手回复]：" + assistant_reply)
        
        print("\n\n")