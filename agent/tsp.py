from ortools.linear_solver import pywraplp


DEMO_CITIES = list(range(1, 9))

# Stops 1–3 only connect through two-way roads.
TWO_WAY_ROADS = [
    (1, 2, 5), (2, 3, 4), (3, 1, 6),
    (1, 4, 3), (1, 5, 5),
    (2, 6, 3),
    (3, 7, 4), (3, 8, 3),
]

# Each of stops 4–8 also has one outgoing one-way road.
DEMO_EDGES = {
    (4, 5): 4, (5, 6): 5, (6, 7): 3, (7, 8): 4, (8, 4): 6,
}
for i, j, duration in TWO_WAY_ROADS:
    DEMO_EDGES[i, j] = duration
    DEMO_EDGES[j, i] = duration


def solve_tsp(cities, edges, depot, required):
    """Solve a directed TSP over the given legal arcs."""
    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        raise RuntimeError("SCIP is unavailable.")
    solver.SetTimeLimit(5_000)

    # Decision variables: arc selection and visit order.
    x = {(i, j): solver.BoolVar(f"x_{i}_{j}") for i, j in edges}
    u = {
        i: solver.NumVar(1, len(cities) - 1, f"u_{i}")
        for i in cities if i != depot
    }

    # Constraint 1: one outgoing and one incoming arc per city.
    for city in cities:
        outgoing = solver.Sum(x[i, j] for i, j in edges if i == city)
        incoming = solver.Sum(x[i, j] for i, j in edges if j == city)
        solver.Add(outgoing == 1, f"outbound_{city}")
        solver.Add(incoming == 1, f"inbound_{city}")

    # Constraint 2: eliminate subtours that exclude the depot.
    for i, j in edges:
        if i != depot and j != depot:
            solver.Add(u[i] + 1 <= u[j] + (len(cities) - 1) * (1 - x[i, j]))

    # Constraint 3: enforce any requested direct moves.
    for i, j in required:
        solver.Add(solver.Sum([x[i, j]] if (i, j) in x else []) == 1)

    solver.Minimize(solver.Sum(edges[arc] * x[arc] for arc in edges))
    status = solver.Solve()
    if status == solver.INFEASIBLE:
        missing_inbound = [i for i in cities if all(j != i for _, j in edges)]
        missing_outbound = [i for i in cities if all(j != i for j, _ in edges)]
        return {
            "status": "infeasible",
            "missing_inbound": missing_inbound,
            "missing_outbound": missing_outbound,
            "blocked_required": [list(arc) for arc in sorted(required - edges.keys())],
        }
    if status not in (solver.OPTIMAL, solver.FEASIBLE):
        return {"status": "not_solved", "solver_code": status}

    successor = {i: j for (i, j), var in x.items() if var.solution_value() > 0.5}
    route = [depot]
    for _ in cities:
        route.append(successor[route[-1]])
    return {
        "status": "optimal" if status == solver.OPTIMAL else "feasible",
        "route": route,
        "travel_time": round(solver.Objective().Value(), 9),
    }
