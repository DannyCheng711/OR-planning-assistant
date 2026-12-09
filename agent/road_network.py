import json
from math import isfinite


def load_network(path):
    """Load a directed adjacency list and any per-question closures."""
    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    adjacency = data["adjacency"]
    ids = {name: i for i, name in enumerate(adjacency, start=1)}
    labels = {i: name for name, i in ids.items()}
    if len(labels) < 2 or data["depot"] not in ids:
        raise ValueError(f"{path}: expected at least two stations and a known depot.")

    edges = {}
    for origin, neighbors in adjacency.items():
        for destination, cost in neighbors.items():
            if destination not in ids or destination == origin:
                raise ValueError(f"{path}: invalid road {origin} → {destination}.")
            if type(cost) not in (int, float) or not isfinite(cost) or cost <= 0:
                raise ValueError(f"{path}: invalid travel time for {origin} → {destination}.")
            edges[ids[origin], ids[destination]] = cost

    closures = {}
    for case_id, closed_neighbors in data.get("closed_by_question", {}).items():
        closed = set()
        for origin, destinations in closed_neighbors.items():
            for destination in destinations:
                arc = (ids.get(origin), ids.get(destination))
                if arc not in edges:
                    raise ValueError(f"{path}: {case_id} closes unknown road {origin} → {destination}.")
                closed.add(arc)
        closures[case_id] = closed
    return labels, edges, ids[data["depot"]], closures


def scenario_state(labels, edges, depot, closed=()):
    return {
        "stations": labels,
        "depot": depot,
        "times": edges.copy(),
        "closed": set(closed),
        "last_result": None,
        "agent_history": [],
    }
