from math import atan2, cos, degrees, hypot, sin, tau

import streamlit as st


AXES = {
    axis: {
        "field": axis, "type": "quantitative", "axis": None,
        "scale": {"domain": [-0.24, 1.24]},
    }
    for axis in ("x", "y")
}


def render_route_map(state):
    stations = state["stations"]
    positions = {
        station: (0.5 + 0.5 * sin(tau * index / len(stations)),
                  0.5 + 0.5 * cos(tau * index / len(stations)))
        for index, station in enumerate(stations)
    }
    result = state["last_result"] or {}
    closed = {tuple(arc) for arc in result.get("closed", state["closed"])}
    costs = state["times"].copy()
    if result.get("preview"):
        for change in result.get("changes", []):
            if change["action"] in ("add_arc", "set_time"):
                arc = (change["origin"], change["destination"])
                costs[arc] = change["time"]
    roads = []
    for i, j in costs:
        x, y = positions[i]
        end_x, end_y = positions[j]
        dx, dy = end_x - x, end_y - y
        length = hypot(dx, dy)
        # Offset opposing directions so each has its own line and arrow.
        offset = 0.023 if (j, i) in costs else 0
        offset_x, offset_y = -offset * dy / length, offset * dx / length
        status = "封閉" if (i, j) in closed else "開放"
        roads.append({
            "road": f"{stations[i]} → {stations[j]}", "status": status,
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
            "domain": ["開放", "封閉"],
            "range": ["#8495ac", "#dc4848"],
        },
        "legend": {"orient": "bottom"},
    }
    tooltip = [
        {"field": "road", "title": "路段"},
        {"field": "status", "title": "狀態"},
    ]
    nodes = {"values": [
        {"x": x, "y": y, "label": stations[i], "name": stations[i]}
        for i, (x, y) in positions.items()
    ]}
    st.subheader("試算路網" if result.get("preview") else "目前路網")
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
    selected_arc = st.selectbox(
        "路段行車時間",
        sorted(costs, key=lambda arc: (stations[arc[0]], stations[arc[1]])),
        index=None,
        format_func=lambda arc: f"{stations[arc[0]]} → {stations[arc[1]]}",
        placeholder="選擇路段",
    )
    if selected_arc is not None:
        st.write(f"{costs[selected_arc]:g} 分鐘")
