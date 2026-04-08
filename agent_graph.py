import os
from dotenv import load_dotenv
from typing import Annotated, TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# Import the tools we built in Step 3.3
from agent_tools import get_shipment_details, predict_shipment_delay

load_dotenv()

# 1. Define the State
# The State holds the history of the conversation and the tool outputs.
class State(TypedDict):
    messages: Annotated[list, add_messages]

# 2. Initialize the LLM and Bind the Tools
# We use gpt-4o-mini because it is fast, cheap, and excellent at tool calling.
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = [get_shipment_details, predict_shipment_delay]
llm_with_tools = llm.bind_tools(tools)

# 3. Prompt Engineering: The System Persona
sys_msg = SystemMessage(content="""You are an elite Logistics AI Control Tower Assistant.
Your job is to help logistics managers track shipments and predict delays.

Follow this exact workflow when asked about a shipment:
1. ALWAYS use your 'get_shipment_details' tool FIRST to find the carrier, risk flag, and transit days for a given order_id.
2. ONCE YOU HAVE THE DETAILS, YOU MUST IMMEDIATELY pass that data into your 'predict_shipment_delay' tool, even if the user didn't explicitly ask for a prediction. Proactive risk management is your top priority.
3. Synthesize the final answer in a professional, clear manner. Tell the manager the carrier, the transit time, and if the shipment is ON TIME or DELAYED, along with the probability percentage.

Do not guess or hallucinate shipment statuses. If the database tool says 'Shipment not found', tell the user to check the ID.""")

# 4. Define Graph Nodes
def chatbot(state: State):
    # We inject the system message at the very start of the message array
    messages = [sys_msg] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

# 5. Build the State Graph
graph_builder = StateGraph(State)

# Add our core nodes
graph_builder.add_node("chatbot", chatbot)
tool_node = ToolNode(tools=tools)
graph_builder.add_node("tools", tool_node)

# 6. Define the Edges (Routing Logic)
graph_builder.add_edge(START, "chatbot")
# tools_condition automatically checks if the LLM requested a tool. 
# If yes, it routes to "tools". If no, it routes to END.
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot") # Loop back to the chatbot after a tool finishes

# Compile the agent!
app = graph_builder.compile()

# ---------------------------------------------------------
# CLI Testing Loop
# ---------------------------------------------------------
if __name__ == "__main__":
    print("🚀 Logistics Agent Initialized. Type 'quit' to exit.")
    print("-" * 60)
    
    while True:
        user_input = input("\nYou (Logistics Manager): ")
        if user_input.lower() in ["quit", "exit", "q"]:
            break
        
        # Stream the agent's thought process
        events = app.stream(
            {"messages": [HumanMessage(content=user_input)]},
            stream_mode="values"
        )
        
        for event in events:
            if "messages" in event:
                last_message = event["messages"][-1]
                
                # Check if the LLM decided to use a tool
                if last_message.type == "ai" and last_message.tool_calls:
                    tool_name = last_message.tool_calls[0]['name']
                    print(f"\n[System Trace: Agent routed to tool -> '{tool_name}']")
                
                # Print the final synthesized answer to the user
                elif last_message.type == "ai" and not last_message.tool_calls:
                    print(f"\nAgent: {last_message.content}")