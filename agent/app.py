import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from pydantic_ai.exceptions import AgentRunError, ModelHTTPError

from agent.assistant import chat
from agent.road_network import load_network, scenario_state
from agent.route_map import render_route_map
from agent.run_exp import configure_benchmark_license


st.set_page_config(page_title="TSP 路線助理", layout="wide")
st.title("TSP 路線助理")
st.html("""
<style>
/* Hide prior render elements while Streamlit redraws the conversation. */
.st-key-chat-panel [data-stale="true"] {
    display: none;
}
</style>
""")

root = Path(__file__).resolve().parents[1]
load_dotenv(root / ".env")
load_dotenv(root / "optichat" / "OptiChat" / ".env")
key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL")

if "demo_session" not in st.session_state:
    labels, edges, depot, _ = load_network(Path(__file__).parent / "benchmarks" / "demo_graph.txt")
    st.session_state.demo_session = {
        "state": scenario_state(labels, edges, depot),
        "messages": [],
    }
session = st.session_state.demo_session
state = session["state"]
messages = session["messages"]

map_column, chat_column = st.columns([1, 2])
with chat_column, st.container(key="chat-panel"):
    st.subheader("對話")
    if not key:
        st.info("請在 .env 設定 GEMINI_API_KEY 後開始對話。")
    history = st.container(height=440)
    prompt = st.chat_input("輸入路線需求或追問", disabled=not key)

with history:
    for message in messages:
        st.chat_message(message["role"]).write(message["content"])

    if prompt:
        st.chat_message("user").write(prompt)
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("assistant"):
            reply_slot = st.empty()
            with reply_slot.container(), st.spinner("處理路線需求…"):
                configure_benchmark_license()
                try:
                    reply = chat(key, model, prompt, state)
                except (AgentRunError, ModelHTTPError) as error:
                    reason = getattr(error, "status_code", None) or type(error).__name__
                    reply = f"這次的 Gemini 請求未完成（{reason}）。"
            reply_slot.write(reply)
        messages.append({"role": "assistant", "content": reply})

with map_column:
    render_route_map(state)
