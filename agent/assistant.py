import json
from typing import Literal

from pydantic import BaseModel, Field, StrictInt
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.usage import UsageLimits

from agent.tsp import solve_tsp



PROMPT = """你是協助調整單車巡迴路線的助理。
從指定的出發點開始，每站造訪一次後回到起點，以總行車時間最短為目標。
每輪會收到站點名稱、出發點、有向路段、時間和必走路段。工具參數使用站點 ID。
使用者要求排路線或提出明確改動時，呼叫 solve_tsp。只送這次要求的改動，
未提及的設定沿用。what-if、假設或比較用 preview=true，不改目前設定。
如果封路方向不清楚，先問是單向還是雙向。資訊不足時先問，不猜測。
路線、時間、比較和可行性以工具結果為準；有解且狀態為 optimal 才稱最優。
如果沒有證據證明不可行原因，不要編造。其他需求例如時窗或多台車超出目前範圍。"""

class Station(BaseModel):
    id: StrictInt
    name: str = Field(min_length=1)


class Road(BaseModel):
    origin: StrictInt
    destination: StrictInt
    time: float = Field(gt=0, allow_inf_nan=False)


class Network(BaseModel):
    stations: list[Station] = Field(min_length=2)
    depot: StrictInt
    roads: list[Road]


def new_scenario(payload, source):
    network = Network.model_validate_json(payload)
    stations = {station.id: station.name for station in network.stations}
    if len(stations) != len(network.stations):
        raise ValueError("站點 ID 不可重複。")
    if network.depot not in stations:
        raise ValueError("出發點不在站點清單中。")

    times = {}
    for road in network.roads:
        arc = (road.origin, road.destination)
        if road.origin not in stations or road.destination not in stations:
            raise ValueError(f"路段 {arc} 含有未知的站點。")
        if road.origin == road.destination or arc in times:
            raise ValueError(f"路段 {arc} 不可重複或指向同一站點。")
        times[arc] = road.time

    return {
        "source": source, "stations": stations, "depot": network.depot,
        "times": times, "closed": set(), "required": set(),
        "last_result": None, "agent_history": [],
    }


class RoadChange(BaseModel):
    action: Literal["close", "reopen", "require", "unrequire", "set_time"]
    origin: int
    destination: int
    time: float | None = Field(default=None, gt=0, allow_inf_nan=False)


def apply_and_solve(state: dict, changes: list[RoadChange], preview: bool):
    times = state["times"].copy()
    closed = state["closed"].copy()
    required = state["required"].copy()
    for change in changes:
        arc = (change.origin, change.destination)
        if arc not in times:
            raise ModelRetry(f"未知路段 {arc}。請只使用目前情境中的路段。")
        if change.action == "close":
            closed.add(arc)
        elif change.action == "reopen":
            closed.discard(arc)
        elif change.action == "require":
            required.add(arc)
        elif change.action == "unrequire":
            required.discard(arc)
        elif change.action == "set_time":
            if change.time is None:
                raise ModelRetry("set_time 必須提供正數行車時間。")
            times[arc] = change.time

    open_roads = {arc: t for arc, t in times.items() if arc not in closed}
    result = solve_tsp(list(state["stations"]), open_roads, state["depot"], required)
    if not preview:
        state["times"] = times
        state["closed"] = closed
        state["required"] = required
    result["preview"] = preview
    result["changes"] = [change.model_dump(exclude_none=True) for change in changes]
    result["closed"] = [list(arc) for arc in sorted(closed)]
    state["last_result"] = result
    return result


def current_scenario(state: dict):
    return {
        "stations": state["stations"],
        "depot": state["depot"],
        "roads": [
            {"origin": i, "destination": j, "time": t,
             "closed": (i, j) in state["closed"],
             "required": (i, j) in state["required"]}
            for (i, j), t in state["times"].items()
        ],
        "last_result": state["last_result"],
    }


def chat(key: str, model: str, prompt: str, state: dict, *, language="Traditional Chinese"):
    assistant = Agent(
        GoogleModel(model, provider=GoogleProvider(api_key=key)),
        instructions=PROMPT + f"\nAlways answer in {language}.\nCurrent scenario: "
        + json.dumps(current_scenario(state)),
        model_settings={"timeout": 30},
    )

    @assistant.tool_plain
    def solve_tsp(changes: list[RoadChange], preview: bool) -> dict:
        """Apply directed road changes and solve. Pass an empty list to solve as-is.

        Set preview to true for a hypothetical change that should not be saved.
        """
        return apply_and_solve(state, changes, preview)

    result = assistant.run_sync(
        prompt,
        message_history=state["agent_history"],
        usage_limits=UsageLimits(request_limit=4, tool_calls_limit=3),
    )
    state["agent_history"] = result.all_messages()
    return result.output or "本輪沒有文字回覆，請查看側欄的求解結果。"
