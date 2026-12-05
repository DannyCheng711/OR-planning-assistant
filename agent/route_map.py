from math import atan2, cos, degrees, hypot, sin, tau

import streamlit as st


# Schematic positions for the three hubs and the five stops on the outer ring.
STOPS = {
    1: (0.40, 0.76), 2: (0.70, 0.43), 3: (0.31, 0.32),
    4: (0.12, 0.93), 5: (0.83, 0.95), 6: (1.0, 0.39),
    7: (0.68, 0.02), 8: (0.04, 0.12),
}
AXES = {
    axis: {
        "field": axis, "type": "quantitative", "axis": None,
        "scale": {"domain": [-0.24, 1.24]},
    }
    for axis in ("x", "y")
}


def render_route_map(state):
    stations = state["stations"]
    positions = STOPS if state["source"] == "demo" else {
        station: (0.5 + 0.5 * sin(tau * index / len(stations)),
                  0.5 + 0.5 * cos(tau * index / len(stations)))
        for index, station in enumerate(stations)
    }
    result = state["last_result"] or {}
    route = result.get("route", [])
    selected = set(zip(route, route[1:]))
    closed = {tuple(arc) for arc in result.get("closed", state["closed"])}
    roads = []
    for i, j in state["times"]:
        x, y = positions[i]
        end_x, end_y = positions[j]
        dx, dy = end_x - x, end_y - y
        length = hypot(dx, dy)
        # Offset opposing directions so each has its own line and arrow.
        offset = 0.023 if (j, i) in state["times"] else 0
        offset_x, offset_y = -offset * dy / length, offset * dx / length
        status = "封閉" if (i, j) in closed else "巡迴路線" if (i, j) in selected else "開放"
        roads.append({
            "road": f"{i} → {j}", "status": status,
            "x": x + offset_x + 0.10 * dx,
            "y": y + offset_y + 0.10 * dy,
            "x2": end_x + offset_x - 0.10 * dx,
            "y2": end_y + offset_y - 0.10 * dy,
            "arrow_x": x + offset_x + 0.72 * dx,
            "arrow_y": y + offset_y + 0.72 * dy,
            "angle": degrees(atan2(dx, dy)) % 360,
        })

    road_color = {
        "field": "status", "type": "nominal", "title": None,
        "scale": {
            "domain": ["開放", "封閉", "巡迴路線"],
            "range": ["#8495ac", "#dc4848", "#087f5b"],
        },
        "legend": {"orient": "bottom"},
    }
    tooltip = [
        {"field": "road", "title": "路段"},
        {"field": "status", "title": "狀態"},
    ]
    nodes = {"values": [
        {"x": x, "y": y, "label": str(i), "name": stations[i]}
        for i, (x, y) in positions.items()
    ]}
    st.subheader("目前路網")
    if result.get("preview"):
        st.caption("試算情境，正式設定維持原樣。")
    if route:
        st.caption(f"{' → '.join(map(str, route))} · 總行車時間 {result['travel_time']:g}")
    elif result.get("status") == "infeasible":
        st.caption("此情境無可行巡迴。")

    st.vega_lite_chart({
        "height": 410,
        "layer": [
            {
                "data": {"values": roads},
                "mark": {"type": "rule", "strokeWidth": 3},
                "encoding": {
                    **AXES, "x2": {"field": "x2"}, "y2": {"field": "y2"},
                    "color": road_color, "tooltip": tooltip,
                },
            },
            {
                "data": {"values": roads},
                "mark": {"type": "point", "shape": "triangle-up", "filled": True, "size": 135},
                "encoding": {
                    "x": {**AXES["x"], "field": "arrow_x"},
                    "y": {**AXES["y"], "field": "arrow_y"},
                    "angle": {"field": "angle", "type": "quantitative", "scale": None},
                    "color": road_color, "tooltip": tooltip,
                },
            },
            {
                "data": nodes, "mark": {"type": "circle", "size": 700, "color": "#19334d", "opacity": 1},
                "encoding": AXES,
            },
            {
                "data": nodes, "mark": {"type": "text", "color": "white", "fontSize": 15},
                "encoding": {
                    **AXES, "text": {"field": "label"},
                    "tooltip": {"field": "name", "title": "站點"},
                },
            },
        ],
        "config": {"view": {"stroke": None}},
    }, use_container_width=True)
