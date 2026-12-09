import json
import re
from typing import Literal

from google.genai.types import HttpRetryOptions
from pydantic import BaseModel, Field, StrictInt
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.usage import UsageLimits

from agent.tsp import apply_and_solve, arc_sensitivity, suggest_repair



PROMPT = """你是單車巡迴路線最佳化助理。

目標是從指定起點出發，每站造訪一次後回到起點，並最小化總行車時間。

你可以透過工具查詢、求解、分析及調整路網。
工具參數使用站點 ID。每個操作只影響指定方向。
回答一律使用路網顯示的站名，例如 A → B → C，包含路線、封路、診斷與補路建議。
詢問單一路段的行車時間變更門檻，或為何最佳巡迴未使用該路段時，使用 analyze_arc_sensitivity。
用工具回傳的結論、門檻或額外成本回答；若工具未取得確定結果，說明目前無法確認。

操作原則：
- 僅執行使用者明確要求的修改。
- 假設性分析不得修改目前路網。
- 資訊不足或語意不明確時，先詢問使用者。
- 所有數值、路線、診斷及建議均以工具結果為準。
- 不自行假設道路存在或修改路網以恢復可行性。
- 不支援的需求應明確說明，不自行擴充問題定義。

以自然語言解釋工具結果，協助使用者理解最佳化決策。
"""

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


class RoadChange(BaseModel):
    action: Literal["close", "reopen", "set_time", "add_arc"]
    origin: int
    destination: int
    time: float | None = Field(default=None, gt=0, allow_inf_nan=False)


def _name_stations(result: dict, stations: dict[int, str]) -> dict:
    """Use display names in tool feedback while keeping stored results numeric."""
    named = result.copy()
    if "route" in result:
        named["route"] = [stations[city] for city in result["route"]]
    for key in ("closed", "added_arcs"):
        if key in result:
            named[key] = [[stations[i], stations[j]] for i, j in result[key]]
    if "changes" in result:
        named["changes"] = [
            {**change, "origin": stations[change["origin"]], "destination": stations[change["destination"]]}
            for change in result["changes"]
        ]
    if "recommendations" in result:
        named["recommendations"] = [
            {**recommendation, "city": stations[recommendation["city"]]}
            for recommendation in result["recommendations"]
        ]
    for key in ("conflicting_constraints", "conflicting_bounds"):
        if key in result:
            named[key] = [
                re.sub(
                    r"\[(-?\d+(?:,-?\d+)*)\]",
                    lambda match: "[" + ",".join(stations[int(i)] for i in match[1].split(",")) + "]",
                    label,
                )
                for label in result[key]
            ]
    return named


def current_scenario(state: dict):
    stations = state["stations"]
    last_result = state["last_result"]
    return {
        "stations": stations,
        "depot": stations[state["depot"]],
        "roads": [
            {"origin": stations[i], "destination": stations[j], "time": t,
             "closed": (i, j) in state["closed"]}
            for (i, j), t in state["times"].items()
        ],
        "last_result": _name_stations(last_result, stations) if last_result is not None else None,
    }


def chat(key: str, model: str, prompt: str, state: dict, *, language="Traditional Chinese"):
    # agent read current state
    stations = state["stations"]
    assistant = Agent(
        GoogleModel(
            model,
            provider=GoogleProvider( api_key=key, retry_options=HttpRetryOptions(attempts=3) ),
        ),
        instructions=PROMPT + f"\nAlways answer in {language}.\nCurrent scenario: "
        + json.dumps(current_scenario(state)),
        model_settings={"timeout": 30},
    )

    # apply change and solve with or tool
    @assistant.tool_plain
    def solve_tsp(changes: list[RoadChange], preview: bool) -> dict:
        """Apply directed road changes and solve. Pass an empty list to solve as-is.

        Use station IDs. add_arc and set_time require a positive travel time.
        close and reopen operate on existing roads without changing their costs.
        Set preview to true for a hypothetical change that should not be saved.
        """
        try:
            result = apply_and_solve(state, changes, preview)
        except ValueError as error:
            raise ModelRetry(str(error)) from error
        return _name_stations(result, stations)

    # only missing arcs
    @assistant.tool_plain
    def repair_tsp() -> dict:
        """Diagnose infeasibility and suggest directions for missing inbound or outbound arcs."""
        return _name_stations(suggest_repair(state), stations)

    # arc sensitivity
    @assistant.tool_plain
    def analyze_arc_sensitivity(origin: int, destination: int) -> dict:
        """Report arc usage, cost thresholds, and the cost of requiring an open road.

        At break_even_travel_time, optimal tours using and avoiding the road tie.
        """
        arc = (origin, destination)
        if arc not in state["times"] or arc in state["closed"]:
            raise ModelRetry(f"路段 {arc} 目前不可用，請指定已開放的有向路段。")
        open_roads = {edge: t for edge, t in state["times"].items() if edge not in state["closed"]}
        result = arc_sensitivity(stations, open_roads, state["depot"], arc)
        return {
            **result,
            "arc": [stations[origin], stations[destination]],
            "using_arc": _name_stations(result["using_arc"], stations),
            "avoiding_arc": _name_stations(result["avoiding_arc"], stations),
        }

    result = assistant.run_sync(
        prompt,
        message_history=state["agent_history"],
        usage_limits=UsageLimits(request_limit=4, tool_calls_limit=3),
    )
    state["agent_history"] = result.all_messages()
    return result.output or "本輪沒有文字回覆，請查看側欄的求解結果。"
