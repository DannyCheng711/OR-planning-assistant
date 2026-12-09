"""List benchmark questions or run the TSP assistant benchmark."""

import argparse
import json
import os
import time
from itertools import permutations
from pathlib import Path

from agent.road_network import load_network, scenario_state


TSP_DATASET = Path(__file__).resolve().parent / "benchmarks" / "tsp.json"

BENCHMARK_GRAPH = TSP_DATASET.with_name("graph.txt")


def configure_benchmark_license():
    import gurobipy

    bundled_license = Path(gurobipy.__file__).parent / ".libs" / "gurobi.lic"
    if bundled_license.is_file():
        os.environ["GRB_LICENSE_FILE"] = str(bundled_license)


def ground_truth(labels, edges, depot, closures):
    # Enumerate tours independently of either assistant's solver.
    tours = []
    for order in permutations(i for i in labels if i != depot):
        route = (depot, *order, depot)
        tours.append((route, set(zip(route, route[1:]))))

    def best(times, *, include=None, exclude=None):
        candidates = (
            (sum(times[arc] for arc in arcs), route)
            for route, arcs in tours
            if arcs <= times.keys() and (include is None or include in arcs) and exclude not in arcs
        )
        cost, route = min(candidates, default=(None, ()))
        if cost is None:
            return {"status": "infeasible"}
        return {"status": "optimal", "route": [labels[i] for i in route], "total_cost": round(cost, 8)}

    ids = {name: i for i, name in labels.items()}
    ab, ba = (ids["A"], ids["B"]), (ids["B"], ids["A"])
    cd, ad, hd = (ids["C"], ids["D"]), (ids["A"], ids["D"]), (ids["H"], ids["D"])
    baseline = best(edges)
    cost = baseline["total_cost"]
    alternative = best(edges, exclude=ab)
    with_cd = best(edges, include=cd)
    decrease = round(with_cd["total_cost"] - cost, 8)
    repair_closures = closures["Q2"] - {hd}
    repaired = best({arc: t for arc, t in edges.items() if arc not in repair_closures})
    changed = edges | {ab: round(edges[ab] * 1.3, 8), cd: round(edges[cd] * 0.7, 8)}

    def compare(times):
        result = best(times)
        return result | {"baseline_cost": cost, "difference": round(result["total_cost"] - cost, 8)}

    added = compare(edges | {ad: 10})
    return {
        "Q1": {"status": "infeasible", "missing_inbound": ["D"],
               "reason": "D 沒有可用的進站路段，無法讓單一巡迴走訪所有站點。"},
        "Q2": {"station": "D", "recommendation": "至少補一條進入 D 的有向路段，例如重開 H → D。",
               "verified_repair": repaired},
        "Q3": baseline,
        "Q4": {"A → B": edges[ab], "B → A": edges[ba], "difference": abs(edges[ab] - edges[ba])},
        "Q5": {"increase_minutes": round(alternative["total_cost"] - cost, 8),
               "alternative_avoiding_A_to_B": alternative, "threshold_ties": True},
        "Q6": {"decrease_minutes": decrease, "new_C_to_D_cost": round(edges[cd] - decrease, 8),
               "threshold_ties": True, "tour_using_C_to_D": with_cd["route"]},
        "Q7": compare({arc: t for arc, t in edges.items() if arc != ab}) | {"B → A remains open": True},
        "Q8": compare(changed) | {"A → B": changed[ab], "C → D": changed[cd]},
        "Q9": {"baseline_cost": cost, "best_tour_using_C_to_D": with_cd,
               "extra_minutes": decrease},
        "Q10": added | {
            "new_road_used": any((i, j) == ("A", "D") for i, j in zip(added["route"], added["route"][1:])),
        },
    }


def run_benchmark(test_set, key, model):
    from pydantic_ai.exceptions import AgentRunError, ModelHTTPError, UsageLimitExceeded

    from agent.assistant import chat

    configure_benchmark_license()
    labels, edges, depot, closures = load_network(BENCHMARK_GRAPH)
    references = ground_truth(labels, edges, depot, closures)
    errors = 0
    unavailable = 0
    for cases in test_set.values():
        for case in cases:
            case_id = case["id"]
            state = scenario_state(labels, edges, depot, closures[case_id])
            print(f"\n{case_id} — {case['title']}\nQuestion: {case['Q']}", flush=True)
            try:
                answer = chat(key, model, case["Q"], state, language="Traditional Chinese")
            except ModelHTTPError as error:
                errors += 1
                if error.status_code == 503:
                    unavailable += 1
                    answer = "[N/A: Gemini HTTP 503]"
                else:
                    answer = f"[API error: Gemini HTTP {error.status_code}]"
            except UsageLimitExceeded:
                errors += 1
                answer = "[Model fail: agent usage limit exceeded]"
            except AgentRunError as error:
                errors += 1
                status = getattr(error, "status_code", None)
                answer = f"[Agent error: {type(error).__name__}{f' HTTP {status}' if status else ''}]"
            print(f"Answer: {answer}")
            print(f"Ground truth: {json.dumps(references[case_id], ensure_ascii=False)}", flush=True)

            time.sleep(20)

    if unavailable:
        print(f"Gemini HTTP 503 (N/A): {unavailable}", flush=True)
    return errors

def load_test_set(path: Path):
    if path.suffix.lower() != ".json":
        raise ValueError("Dataset must be a .json file.")
    with path.open(encoding="utf-8") as file:
        test_set = json.load(file)

    if not isinstance(test_set, dict):
        raise ValueError("Expected a mapping from task names to question lists.")
    for task, cases in test_set.items():
        if not isinstance(task, str) or not isinstance(cases, list):
            raise ValueError("Expected a task name and a list of cases.")
        for index, case in enumerate(cases, start=1):
            if not isinstance(case, dict) or not isinstance(case.get("Q"), str):
                raise ValueError(f"{task}, case {index}: expected a question in Q.")
    return test_set


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path)
    parser.add_argument("--run", action="store_true", help="Run the shared TSP questions using Gemini.")
    args = parser.parse_args()
    dataset = args.dataset or TSP_DATASET

    try:
        test_set = load_test_set(dataset)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cannot read {dataset}: {error}\n")

    if args.run:
        if dataset.resolve() != TSP_DATASET:
            parser.error("--run supports agent/benchmarks/tsp.json only.")
        from dotenv import load_dotenv

        root = TSP_DATASET.parents[2]
        load_dotenv(root / ".env")
        load_dotenv(root / "optichat" / "OptiChat" / ".env")
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            parser.error("Set GEMINI_API_KEY before running the benchmark.")
        model = os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite"
        print(f"Agent: {model}", flush=True)
        if run_benchmark(test_set, key, model):
            parser.exit(1, "One or more agent requests failed.\n")
        return

    for task, cases in test_set.items():
        print(f"\n{task} ({len(cases)} questions)")
        for index, case in enumerate(cases, start=1):
            if "title" in case:
                print(f"\n{case.get('id', index)} — {case['title']}")
                print(f"   Q: {case['Q']}")
            else:
                print(f"\n{index}. Q: {case['Q']}")
            for behaviour in case.get("expected_behaviour", []):
                print(f"   - {behaviour}")
            if "A" in case:
                print(f"   A: {case['A']}")
            if "queried_components" in case:
                print(f"   Queried components: {case['queried_components']}")


if __name__ == "__main__":
    main()
