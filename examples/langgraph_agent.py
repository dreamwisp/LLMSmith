"""Evaluating a LangGraph agent with LLMSmith — full trace waterfall included.

Requires:  pip install "llmsmith[langchain]" langgraph langchain-openai

The point: the code under eval does NOT have to use llmsmith.llm(). Any
LangChain/LangGraph program is traced by passing one callback handler — every
graph node becomes a `node` span, every tool a `tool` span, every model call
an `llm` span with token usage, all nested exactly like the LangGraph run
tree (Pregel surfaces everything through callbacks; no internals needed).

Register + run:
    llmsmith register examples.langgraph_agent
    # add cases in the dashboard or via the API, then run the suite
"""
from llmsmith import Check, EvalType, eval
from llmsmith.integrations.langchain import callback_handler


@eval(name="langgraph-research-agent",
      description="LangGraph ReAct agent: must answer with sources, "
                  "bounded to 10 trace spans",
      scoring="weighted", pass_threshold=0.7,
      checks=[
          Check(EvalType.LLM_JUDGE,
                expected="Does the answer address the question with cited sources?"),
          Check(EvalType.TRANSCRIPT, expected={"max_spans": 10}),
          Check(EvalType.LENGTH_RANGE, expected=(30, 2000), weight=0.5),
      ])
async def research_agent(question: str) -> str:
    # Build your graph however you like — this is plain LangGraph.
    from langgraph.prebuilt import create_react_agent
    from langchain_openai import ChatOpenAI

    graph = create_react_agent(
        ChatOpenAI(model="gpt-4o-mini"),
        tools=[],   # add your tools; each call shows as a `tool` span
    )

    # ONE line of integration: bind the ambient LLMSmith tracer.
    handler = callback_handler()

    result = await graph.ainvoke(
        {"messages": [("user", question)]},
        config={"callbacks": [handler]},
    )
    return result["messages"][-1].content
