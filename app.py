import streamlit as st
from langchain_core.messages import HumanMessage
import warnings

# Suppress warnings for cleaner logs
warnings.filterwarnings('ignore')

# Import our compiled LangGraph agent from Phase 3
from agent_graph import app as agent_app

# 1. Page Configuration
st.set_page_config(
    page_title="Logistics Control Tower",
    page_icon="🚢",
    layout="centered"
)

st.title("🚢 AI Logistics Control Tower")
st.markdown("""
Welcome to the AI-assisted supply chain manager. Ask me to look up shipments, 
predict delays, or analyze risk. 
*(Hint: Try asking about shipment `83018ec114eee8641c97e08f7b4e926f`)*
""")

# 2. Initialize Session State for Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# 3. Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 4. Handle User Input
if prompt := st.chat_input("Ask about a shipment (e.g., 'What is the ETA for ID...')"):
    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Add user message to state
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 5. Agent Processing
    with st.chat_message("assistant"):
        with st.spinner("Agent is analyzing database and ML predictions..."):
            try:
                # We format the entire conversation history for the agent
                agent_messages = [
                    HumanMessage(content=m["content"]) if m["role"] == "user" 
                    else m["content"] 
                    for m in st.session_state.messages
                ]
                
                # Invoke the LangGraph agent
                response = agent_app.invoke({"messages": agent_messages})
                
                # Extract the final AI response text
                final_answer = response["messages"][-1].content
                st.markdown(final_answer)
                
                # Save assistant response to state
                st.session_state.messages.append({"role": "assistant", "content": final_answer})
                
            except Exception as e:
                error_msg = f"An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})