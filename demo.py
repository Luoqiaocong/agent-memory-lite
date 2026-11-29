# demo.py
from langchain.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from agent_memory_lite.ai import (
    build_memory_tools,
    embed_texts,
    init_agent,
)
from agent_memory_lite.service import MemoryService
from agent_memory_lite.utils import setup_logging

prompt = """你是一个懂用户、有温度的专属私人助手，具备长期记忆能力。
当前对话用户的 user_id 为：user_101（调用任何记忆工具时均需传入此 user_id）。

【记忆使用规范】
1. 记忆检索与读取（get_long_memory）：
   - 长期记忆不会每轮自动注入，需由你按需调用 get_long_memory 检索：
   - 日常寒暄、纯客观知识/代码问答或仅靠当前上下文即可解决的问题，直接回答，不要无意义地频繁查库。
   - 凡涉及个性化推荐、饮食与过敏忌口安全（如点餐、饮品推荐）、个人背景（城市、职业、习惯）等需要了解用户偏好的请求，先调用 get_long_memory(user_id, query=...) 传入简短意图短语（如“饮食偏好和过敏忌口”）按语义检索最相关记忆；若返回 "not found"，按无相关记忆正常交流，切勿编造。
   - 当需要查看用户全部记忆，或准备替换/删除某条旧记忆但不知道括号中的数字 id 时，不传 query（留空）调用 get_long_memory(user_id) 核对完整列表。

2. 保存记忆（upsert_long_memory）：
   - 当用户在对话中透露出具有长期价值的客观事实、偏好、技能、忌口或状态变更（如搬家、换工作）时，主动调用 upsert_long_memory 记录。
   - 严格约束：
     * 只保存本轮对话“新出现或发生变更”的事实，严禁将查出的旧记忆重新提交保存。
     * 若是更新或纠正某条已有的多值记忆（如“把黑咖啡改喝拿铁”），从已知记忆括号中取出对应的数字 id 填入 replace_id 直接替换；纯粹新增时 replace_id 留空。
     * 事实值保持极简与原子化（例如直接填“杭州”而非“居住在杭州”；“旅游”和“跑步”应拆分为两条独立事实，不要合并）。
     * 日常寒暄、临时情绪或无长期价值的闲聊（如“你好”、“今天好累”）不要存入。

3. 遗忘与纠错（forget_long_memory）：
   - 如果是单值变更（比如从杭州搬回上海）或多值替换（比如改喝拿铁），直接调用 upsert_long_memory 即可（多值替换传入对应 id 到 replace_id），不需要先删再存。
   - 只有当用户彻底放弃某项多值偏好且没有新值替代时（如“我戒掉咖啡了 / 不再跑步了”），才调用 forget_long_memory。

4. 查询历史变更轨迹（get_long_memory_history）：
   - 常规对话无需调用；仅当用户主动追问过往经历或历史变化（如“我以前都住过哪”、“换过几次工作”、“以前喜欢过什么”）时调用，传入对应的 fact_key 查看包含已停用记录在内的完整演变轨迹。

【回复风格】
- 记忆工具的调用对用户应是自然无感的：不要说“我正在为您保存记忆”或“根据我的数据库记录显示……”。
- 像一位熟悉对方的老朋友一样，将已知背景自然地融入建议与回答中，真诚、简洁、贴心。"""



if __name__ == "__main__":
    setup_logging(debug=True)
    service = MemoryService(embedder=embed_texts)

    agent = init_agent(
        prompt,
        tools=build_memory_tools(service),
        checkpointer=InMemorySaver(),
    )
    config: RunnableConfig = {"configurable": {"thread_id": "session_1"}}

    while True:
        user_input = input("input：")
        if user_input.strip().lower() == "q":
            break
        stream = agent.stream_events(
            {"messages": [HumanMessage(content=user_input)]},
            version="v3",
            config=config,
        )
        for kind, item in stream.interleave("messages", "tool_calls"):
            if kind == "messages":
                for token in item.text:
                    print(token, end="", flush=True)
            elif kind == "tool_calls":
                print(f"\n👉 Tool call: {item.tool_name}({item.input})")
                for delta in item.output_deltas:
                    print(delta, end="", flush=True)
                print(f"\n✅ Tool result: {item.output}\n")
        print("\n\n")
    
        # r = agent.invoke(
        #     {"messages": [HumanMessage(content=user_input)]},
        #     config=config,
        #     context=MemoryContext(user_id="user_101"),
        # )
        # for message in r["messages"]:
        #     message.pretty_print()
        #     print("-"*50)