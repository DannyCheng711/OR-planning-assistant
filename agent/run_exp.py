"""Inspect OptiChat datasets or run the TSP assistant benchmark."""

import argparse
import json
import os
import pickle
import time
from itertools import permutations
from pathlib import Path


DEFAULT_DATASET = (
    Path(__file__).resolve().parents[1]
    / "optichat" / "OptiChat" / "test_set" / "code_testset" / "trip.pkl"
)
TSP_DATASET = Path(__file__).resolve().parent / "benchmarks" / "tsp.json"


def benchmark_context():
    from agent.tsp import DEMO_EDGES

    # D is demo stop 8 so C → D exists. Add A → D for Q8 and B → E
    # so that relaxing B → C in Q2 allows a complete tour.
    labels = dict(enumerate("ABCEFGHD", start=1))
    edges = DEMO_EDGES | {(1, 8): 12, (2, 4): 20}
    required_cycle = {(1, 2), (2, 3), (3, 1)}
    return labels, edges, required_cycle


def ground_truth(labels, edges, cycle):
    # Exhaustively enumerate this small fixture independently of the agent solver.
    def best(times=edges, required=(), optional=(), penalty=0):
        candidates = []
        for skipped in (None, *optional):
            for order in permutations(i for i in labels if i not in (1, skipped)):
                route = (1, *order, 1)
                arcs = list(zip(route, route[1:]))
                if set(required).issubset(arcs) and all(arc in times for arc in arcs):
                    travel = sum(times[arc] for arc in arcs)
                    fee = penalty if skipped is not None else 0
                    candidates.append((travel + fee, route, travel, fee, skipped))
        if not candidates:
            return {"status": "infeasible"}
        cost, route, travel, fee, skipped = min(candidates)
        return {
            "status": "optimal", "route": [labels[i] for i in route],
            "travel_cost": round(travel, 8), "penalty_cost": fee,
            "total_cost": round(cost, 8), "skipped": labels.get(skipped),
        }

    base = best()
    closed = best(times={a: t for a, t in edges.items() if a != (1, 2)})
    changed = best(times=edges | {(1, 2): edges[1, 2] * 1.2, (3, 8): edges[3, 8] * 0.7})
    forced = best(required={(1, 8)})
    optional_c = best(optional=(3,))
    penalized = best(optional=tuple(i for i in labels if i != 1), penalty=50)
    restored = {}
    for arc in sorted(cycle):
        result = best(required=cycle - {arc})
        if result["status"] == "optimal":
            restored[" → ".join(labels[i] for i in arc)] = result
    c = base["total_cost"]
    return {
        "Q1": best(required=cycle) | {"reason": "Required A → B → C → A subtour excludes other mandatory stops."},
        "Q2": {"minimum_removed": 1, "feasible_single_arc_relaxations": restored},
        "Q3": base,
        "Q4": {"A → B": edges[1, 2], "B → A": edges[2, 1], "difference": abs(edges[1, 2] - edges[2, 1])},
        "Q5": "The optimum cannot decrease. Ask for the increase before re-solving; LP RHS shadow prices do not apply.",
        "Q6": closed | {"baseline_cost": c, "difference": closed["total_cost"] - c, "B → A remains open": True},
        "Q7": changed | {"baseline_cost": c, "A → B": [edges[1, 2], edges[1, 2] * 1.2],
                         "C → D": [edges[3, 8], round(edges[3, 8] * 0.7, 8)],
                         "percentage_change": round(100 * (changed["total_cost"] - c) / c, 4)},
        "Q8": forced | {"baseline_cost": c, "difference": forced["total_cost"] - c,
                        "percentage_change": round(100 * (forced["total_cost"] - c) / c, 4)},
        "Q9": optional_c | {"baseline_cost": c, "savings": c - optional_c["total_cost"],
                            "percentage_saved": round(100 * (c - optional_c["total_cost"]) / c, 4)},
        "Q10": penalized | {"baseline_cost": c, "savings": c - penalized["total_cost"]},
    }


def run_benchmark(test_set, key, model):
    from pydantic_ai.exceptions import AgentRunError

    from agent.assistant import chat

    labels, edges, cycle = benchmark_context()
    references = ground_truth(labels, edges, cycle)
    errors = 0
    first_case = True
    for cases in test_set.values():
        for case in cases:
            if not first_case:
                time.sleep(3)
            first_case = False
            case_id = case["id"]
            state = {
                "stations": labels, "depot": 1, "times": edges.copy(),
                "closed": set(), "required": cycle.copy() if case_id in ("Q1", "Q2") else set(),
                "last_result": None, "agent_history": [],
            }
            print(f"\n{case_id} — {case['title']}\nQuestion: {case['Q']}", flush=True)
            try:
                answer = chat(key, model, case["Q"], state, language="English")
            except AgentRunError as error:
                errors += 1
                status = getattr(error, "status_code", None)
                answer = f"[Agent error: {type(error).__name__}{f' HTTP {status}' if status else ''}]"
            print(f"Answer: {answer}")
            print(f"Ground truth: {json.dumps(references[case_id], ensure_ascii=False)}", flush=True)
    return errors


class DatasetUnpickler(pickle.Unpickler):
    """Read plain data without importing or invoking pickle globals."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unsupported pickle global: {module}.{name}")


def load_test_set(path: Path):
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as file:
            test_set = json.load(file)
    else:
        with path.open("rb") as file:
            test_set = DatasetUnpickler(file).load()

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
    parser.add_argument("--run", action="store_true", help="Run the ten TSP questions using Gemini.")
    args = parser.parse_args()
    dataset = args.dataset or (TSP_DATASET if args.run else DEFAULT_DATASET)

    try:
        test_set = load_test_set(dataset)
    except (OSError, EOFError, ValueError, pickle.UnpicklingError) as error:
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
