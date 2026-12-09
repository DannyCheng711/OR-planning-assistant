from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

import pyomo.environ as pyo
from gurobipy import GurobiError
from pyomo.common.errors import ApplicationError
from pyomo.core.expr import LinearExpression

if TYPE_CHECKING:
    from agent.assistant import RoadChange


class RouteLeg(TypedDict):
    origin: int
    destination: int
    travel_time: float


class SolveResult(TypedDict):
    status: Literal["optimal", "feasible", "infeasible", "not_solved"]
    route: list[int]
    travel_time: float | None
    route_legs: NotRequired[list[RouteLeg]]
    solver_code: NotRequired[int]
    solver_error: NotRequired[str]
    conflict_status: NotRequired[Literal["found", "not_solved"]]
    conflicting_constraints: NotRequired[list[str]]
    conflicting_bounds: NotRequired[list[str]]
    iis_minimal: NotRequired[bool]


def build_model(cities, edges, depot):
    model = pyo.ConcreteModel()
    # set
    model.N = pyo.Set(initialize=list(cities))
    model.A = pyo.Set(dimen=2, initialize=list(edges))
    model.C = pyo.Set(initialize=[i for i in model.N if i != depot])
    # param
    model.dij = pyo.Param(model.A, initialize=edges)
    # vars
    model.x = pyo.Var(model.A, domain=pyo.Binary)
    model.u = pyo.Var(model.C, bounds=(1, len(model.N) - 1))

    # Each city must have one incoming and one outgoing arc.
    # Start each sum with a Pyomo expression so empty sums still reach the solver.
    model.outbound = pyo.Constraint(model.N)
    model.inbound = pyo.Constraint(model.N)
    for city in model.N:
        outgoing = pyo.quicksum((model.x[i, j] for i, j in model.A if i == city), start=LinearExpression())
        incoming = pyo.quicksum((model.x[i, j] for i, j in model.A if j == city), start=LinearExpression())
        model.outbound[city] = outgoing == 1 # create N outbound constraints
        model.inbound[city] = incoming == 1 # create N inbound constraints

    # MTZ constraints eliminate cycles that exclude the depot.
    model.mtz = pyo.Constraint(model.A)
    for i, j in model.A:
        if i != depot and j != depot:
            model.mtz[i, j] = (
                model.u[i] + 1 <= model.u[j] + (len(model.N) - 1) * (1 - model.x[i, j])
            )

    model.obj = pyo.Objective(expr=sum(model.dij[arc] * model.x[arc] for arc in model.A))
    return model


# Irreducible Inconsistent Subsystem
def diagnose_iis(model, solver):
    # Like OptiChat's write_iis, ask Gurobi for the IIS of the Pyomo model.
    # Read the flags directly to preserve constraint indices and variable bounds.
    try:
        solver._solver_model.computeIIS()
        # conflict constraints
        constraints = [
            con.name for con in model.component_data_objects(pyo.Constraint, active=True)
            if solver.get_linear_constraint_attr(con, "IISConstr")
        ]
        bounds = []
        for var in model.component_data_objects(pyo.Var, active=True):
            if var.is_binary():
                continue
            # lower bound, upper bound would be the issue of conflict
            for attribute, bound in (("IISLB", "lower"), ("IISUB", "upper")):
                if solver.get_var_attr(var, attribute):
                    bounds.append(f"{var.name} ({bound})")

        return {
            "conflict_status": "found",
            "conflicting_constraints": constraints,
            "conflicting_bounds": bounds,
            "iis_minimal": bool(solver.get_model_attr("IISMinimal")),
        }
    except GurobiError as error:
        return {"conflict_status": "not_solved", "solver_error": str(error)}


def suggest_repair(state: dict) -> dict:
    """Report IIS findings and suggest missing directions at each station."""
    open_roads = {arc: duration for arc, duration in state["times"].items()
                  if arc not in state["closed"]}
    result = solve(state["stations"], open_roads, state["depot"])

    recommendations = []
    if result["status"] == "infeasible":
        origins = {i for i, _ in open_roads}
        destinations = {j for _, j in open_roads}
        for city in state["stations"]:
            directions = []
            if city not in destinations:
                directions.append("inbound")
            if city not in origins:
                directions.append("outbound")
            # only when there is a missing arc in the graph
            if directions:
                recommendations.append({"city": city, "add_arcs": directions})
    return {**result, "recommendations": recommendations}


def apply_and_solve(state: dict, changes: list[RoadChange], preview: bool):
    stations = state["stations"]
    times = state["times"].copy()
    closed = state["closed"].copy()

    for change in changes:
        arc = (change.origin, change.destination)
        # check arc feasible or not
        if change.origin not in stations or change.destination not in stations:
            raise ValueError(f"路段 {arc} 含有未知站點，請使用目前路網的站點 ID。")
        if change.origin == change.destination:
            raise ValueError("路段的起點與終點必須是不同站點。")
        # check add arc action
        if change.action == "add_arc":
            if arc in times:
                raise ValueError(f"路段 {arc} 已存在，請使用 set_time 或 reopen。")
        elif arc not in times:
            raise ValueError(f"未知路段 {arc}。新增路段請使用 add_arc。")
        # check change action
        if change.action in ("add_arc", "set_time"):
            if change.time is None:
                raise ValueError(f"{change.action} 必須提供正數行車時間。")
            times[arc] = change.time
        elif change.action == "close":
            closed.add(arc)
        elif change.action == "reopen":
            closed.discard(arc)

    open_roads = {arc: t for arc, t in times.items() if arc not in closed}
    result = solve(stations, open_roads, state["depot"])
    added_arcs = [list(arc) for arc in sorted(times.keys() - state["times"].keys())]
    # preview or not
    if not preview:
        state["times"] = times
        state["closed"] = closed

    result["preview"] = preview
    result["changes"] = [change.model_dump(exclude_none=True) for change in changes]
    if added_arcs:
        result["added_arcs"] = added_arcs
    result["closed"] = [list(arc) for arc in sorted(closed)]
    state["last_result"] = result
    return result


def solve(cities, edges, depot, *, fixed_arc: tuple[tuple[int, int], Literal[0, 1]] | None = None) -> SolveResult:
    model = build_model(cities, edges, depot)
    no_route: SolveResult = {"status": "not_solved", "route": [], "travel_time": None}
    options = {"TimeLimit": 5, "DualReductions": 0, "OutputFlag": 0}
    if fixed_arc is not None:
        arc, value = fixed_arc
        model.x[arc].fix(value)
        options.update({"MIPGap": 0, "MIPGapAbs": 0})

    try:
        with pyo.SolverFactory("gurobi_persistent", manage_env=True) as solver:
            solver.options.update(options)
            solver.set_instance(model, symbolic_solver_labels=True)
            results = solver.solve(load_solutions=False)
            status = results.solver.termination_condition

            if status == pyo.TerminationCondition.infeasible:
                details = diagnose_iis(model, solver) if fixed_arc is None else {}
                return {**no_route, "status": "infeasible", **details}
            if not solver.get_model_attr("SolCount"):
                return {**no_route, "solver_code": solver.get_model_attr("Status")}
            solver.load_vars()
    except Exception as error:
        # Pyomo can wrap a Gurobi initialization error during set_instance().
        if isinstance(error, (GurobiError, ApplicationError)):
            return {**no_route, "solver_error": str(error)}
        if isinstance(error.__context__, GurobiError):
            return {**no_route, "solver_error": str(error.__context__)}
        raise

    successor = {i: j for i, j in model.A if pyo.value(model.x[i, j]) > 0.5}
    route = [depot]
    for _ in model.N:
        route.append(successor[route[-1]])
    return {
        "status": "optimal" if status == pyo.TerminationCondition.optimal else "feasible",
        "route": route,
        "route_legs": [
            {"origin": i, "destination": j, "travel_time": float(pyo.value(model.dij[i, j]))}
            for i, j in zip(route, route[1:])
        ],
        "travel_time": round(pyo.value(model.obj), 9),
    }

def arc_sensitivity(cities, edges, depot, arc):
    """Classify how changing one arc's cost affects optimal tours."""
    cities = tuple(cities)
    using_arc = solve(cities, edges, depot, fixed_arc=(arc, 1)) # with specific arc
    avoiding_arc = solve(cities, edges, depot, fixed_arc=(arc, 0)) # without specific arc

    result = {
        "arc": list(arc),
        "current_travel_time": edges[arc],
        "using_arc": using_arc,
        "avoiding_arc": avoiding_arc,
    }

    using_status = using_arc["status"]
    avoiding_status = avoiding_arc["status"]

    if (using_status not in ("optimal", "infeasible") or avoiding_status not in ("optimal", "infeasible")):
        return {**result, "status": "not_solved"}

    if using_status == "infeasible" and avoiding_status == "infeasible":
        return {**result, "status": "infeasible"}

    result["status"] = "optimal"

    if using_status == "infeasible":
        return {
            **result,
            "conclusion": "arc_cannot_be_used",
            "current_optimal_arc_usage": "none",
        }

    if avoiding_status == "infeasible":
        return {
            **result,
            "conclusion": "arc_is_required",
            "current_optimal_arc_usage": "all",
            "increase_unbounded": True,
            "required_decrease": 0,
            "extra_cost_to_force_arc": 0,
        }

    # Z(delta) = min(Z1 + delta, Z0). Both groups tie when delta = Z0 - Z1.
    delta = round(avoiding_arc["travel_time"] - using_arc["travel_time"], 9)
    break_even_time = round(edges[arc] + delta, 9)
    threshold_is_valid = break_even_time > 0

    result.update(
        conclusion="break_even" if threshold_is_valid else "arc_never_optimal_at_positive_cost",
        # all, using current arc can get better cost
        # none, avoiding current act can get better cost
        # some, two options are both best
        current_optimal_arc_usage="all" if delta > 0 else "none" if delta < 0 else "some",
        break_even_travel_time=break_even_time if threshold_is_valid else None,
        allowable_increase=delta if delta >= 0 else None,
        required_decrease=max(0, -delta) if threshold_is_valid else None,
        extra_cost_to_force_arc=max(0, -delta),
    )

    if threshold_is_valid:
        result.update(
            below_threshold="prefer_using_arc",
            above_threshold="prefer_avoiding_arc",
        )

    return result
