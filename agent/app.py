import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from pydantic_ai.exceptions import AgentRunError

from agent.assistant import chat, new_scenario
from agent.route_map import render_route_map
from agent.tsp import DEMO_CITIES, DEMO_EDGES


st.set_page_config(page_title="TSP 路線助理")
st.title("TSP 路線助理")
st.caption("載入路網後，可以用中文要求排路線、封路或試算。")

demo_json = json.dumps({
    "stations": [{"id": i, "name": f"站點 {i}"} for i in DEMO_CITIES],
    "depot": 1,
    "roads": [
        {"origin": i, "destination": j, "time": t}
        for (i, j), t in DEMO_EDGES.items()
    ],
}, ensure_ascii=False, indent=2)


def load_network(payload, source):
    st.session_state.scenario = new_scenario(payload, source)
    st.session_state.messages = []


with st.sidebar:
    mode = st.radio("路網來源", ["使用示範", "上傳路網"])
    if mode == "使用示範":
        reset = st.button("重設示範")
        if reset or st.session_state.get("scenario", {}).get("source") != "demo":
            load_network(demo_json, "demo")
    else:
        st.download_button("下載 JSON 範例", demo_json, "tsp-network.json", "application/json")
        file = st.file_uploader("上傳路網資料", type=["json"])
        if st.button("載入路網", disabled=file is None):
            try:
                load_network(file.getvalue(), "upload")
            except ValueError as error:
                st.error(f"無法載入路網：{error}")

if mode == "上傳路網" and st.session_state.get("scenario", {}).get("source") != "upload":
    st.info("請在側欄上傳 JSON 路網資料，再按「載入路網」。")
    st.stop()

state = st.session_state.scenario
st.caption(f"目前有 {len(state['stations'])} 個站點，從 {state['stations'][state['depot']]} 出發。")
map_area = st.container()

root = Path(__file__).resolve().parents[1]
load_dotenv(root / ".env")
load_dotenv(root / "optichat" / "OptiChat" / ".env")
key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite"

for message in st.session_state.messages:
    st.chat_message(message["role"]).write(message["content"])

if not key:
    st.info("請在專案或 OptiChat 的 .env 中設定 GEMINI_API_KEY。")
prompt = st.chat_input("輸入你的路線需求", disabled=not key)
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)
    with st.chat_message("assistant"):
        with st.spinner("處理路線需求…"):
            try:
                reply = chat(key, model, prompt, state)
            except AgentRunError as error:
                reply = f"Gemini 請求失敗（{getattr(error, 'status_code', None) or type(error).__name__}）。若已完成求解，結果會顯示於側欄。"
        st.write(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})

with map_area:
    render_route_map(state)

with st.sidebar:
    st.subheader("目前路段")
    st.table([
        {"路段": f"{i} → {j}", "時間": t, "封閉": (i, j) in state["closed"],
         "必走": (i, j) in state["required"]}
        for (i, j), t in state["times"].items()
    ])
    if state["last_result"]:
        st.subheader("最近一次求解")
        st.json(state["last_result"])
