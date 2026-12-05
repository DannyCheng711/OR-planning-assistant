from ortools.linear_solver import pywraplp
import time


class ORToolModelService:
    def __init__(self, q, t, a, p, c, M, L, U, b, h, g, w):
        # Daily demand and line capacity
        self.q = q
        self.t = t

        # Processing time, setup cost, and product limits
        self.a = a
        self.c = c
        self.M = M
        self.L = L
        self.U = U

        # Shortage, backlog, and inventory costs and initial conditions
        self.p = p
        self.b = b
        self.h = h
        self.g = g
        self.w = w

    def _create_set(self):
        print("creating sets started ...")
        self.I = {i for i, d in self.q}
        self.K = {k for k, d in self.t}
        self.D = sorted({d for i, d in self.q})
        self.F = set(self.a)

        self.k_by_i = {i: [] for i in self.I}
        self.i_by_k = {k: [] for k in self.K}
        for i, k in sorted(self.F):
            self.k_by_i[i].append(k)
            self.i_by_k[k].append(i)

        print("creating sets finished ...")

    def _init_model(self):
        self.solver = pywraplp.Solver.CreateSolver("SCIP")
        if self.solver is None:
            raise RuntimeError("The SCIP solver is unavailable.")

    def _set_variable(self):
        print("setting variables started ...")
        self.x = {}
        self.y = {}
        self.s = {}
        self.u = {}
        self.z = {}
        self.v = {}
        infinity = self.solver.infinity()

        # Production quantities and horizon-wide setups
        for i, k in sorted(self.F):
            self.y[i, k] = self.solver.BoolVar(f"y_{i}_{k}")
            for d in self.D:
                self.x[i, k, d] = self.solver.IntVar(0, infinity, f"x_{i}_{k}_{d}")

        # Product selection, rejected demand, backlog, and inventory
        for i in sorted(self.I):
            self.u[i] = self.solver.BoolVar(f"u_{i}")
            self.z[i, 0] = self.solver.IntVar(0, infinity, f"z_{i}_0")
            self.v[i, 0] = self.solver.IntVar(0, infinity, f"v_{i}_0")
            for d in self.D:
                self.s[i, d] = self.solver.IntVar(0, infinity, f"s_{i}_{d}")
                self.z[i, d] = self.solver.IntVar(0, infinity, f"z_{i}_{d}")
                self.v[i, d] = self.solver.IntVar(0, infinity, f"v_{i}_{d}")

        print("setting variables finished ...")

    def _set_constraint(self):
        print("setting constraints started ...")
        add = self.solver.Add
        total = self.solver.Sum

        # C1: Daily capacity on each line
        for k in sorted(self.K):
            for d in self.D:
                used_capacity = total(
                    self.a[i, k] * self.x[i, k, d] for i in self.i_by_k[k]
                )
                add(used_capacity <= self.t[k, d], f"C1_{k}_{d}")

        # C2: Inventory and backlog balance across days
        for i in sorted(self.I):
            for d in self.D:
                production = total(self.x[i, k, d] for k in self.k_by_i[i])
                add(
                    self.v[i, d - 1] + production + self.z[i, d]
                    == self.q[i, d] - self.s[i, d] + self.z[i, d - 1] + self.v[i, d],
                    f"C2_{i}_{d}",
                )

        # C3a/C3b: A setup is active exactly when the pair produces
        for i, k in sorted(self.F):
            for d in self.D:
                add(self.x[i, k, d] <= self.M * self.y[i, k], f"C3a_{i}_{k}_{d}")
            production = total(self.x[i, k, d] for d in self.D)
            add(self.y[i, k] <= production, f"C3b_{i}_{k}")

        # C4: Distinct products per line
        for k in sorted(self.K):
            setups = total(self.y[i, k] for i in self.i_by_k[k])
            add(setups <= self.L[k], f"C4_{k}")

        # C5/C6: A product is selected exactly when at least one line uses it
        for i, k in sorted(self.F):
            add(self.y[i, k] <= self.u[i], f"C5_{i}_{k}")
        for i in sorted(self.I):
            setups = total(self.y[i, k] for k in self.k_by_i[i])
            add(self.u[i] <= setups, f"C6_{i}")

        # C7: Distinct products across all lines
        add(total(self.u.values()) <= self.U, "C7")

        # C8: Only current-day demand can be permanently rejected
        for i in sorted(self.I):
            for d in self.D:
                add(self.s[i, d] <= self.q[i, d], f"C8_{i}_{d}")

        # C9/C10: Initial inventory and backlog
        for i in sorted(self.I):
            add(self.v[i, 0] == self.g[i], f"C9_{i}")
            add(self.z[i, 0] == self.w[i], f"C10_{i}")

        print("setting constraints finished ...")

    def _set_objective(self):
        total = self.solver.Sum
        shortage_cost = total(self.p[i] * self.s[i, d] for i, d in self.s)
        setup_cost = total(self.c[k] * self.y[i, k] for i, k in self.y)
        backlog_cost = total(self.b[i] * self.z[i, d] for i, d in self.s)
        inventory_cost = total(self.h[i] * self.v[i, d] for i, d in self.s)
        self.solver.Minimize(shortage_cost + setup_cost + backlog_cost + inventory_cost)

    def _optimize_model(self):
        print("solving model started ...")
        self.solver.SetTimeLimit(100_000)  # milliseconds
        status = self.solver.Solve()
        print("solving model finished ...")

        if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            print("Optimal solution found" if status == pywraplp.Solver.OPTIMAL
                  else "Feasible solution found")
            print(f"obj: {self.solver.Objective().Value():g}")
            for d in self.D:
                print(f"Day {d}")
                for i, k in sorted(self.F):
                    quantity = round(self.x[i, k, d].solution_value())
                    if quantity > 0:
                        print(f"  x[{i}, {k}, {d}]: {quantity}")
                for i in sorted(self.I):
                    shortage = round(self.s[i, d].solution_value())
                    backlog = round(self.z[i, d].solution_value())
                    inventory = round(self.v[i, d].solution_value())
                    print(f"  {i}: s={shortage}, z={backlog}, v={inventory}")
        elif status == pywraplp.Solver.INFEASIBLE:
            print("Model is infeasible")
        else:
            print(f"Solver stopped with status {status}")

        return status

    def solve(self):
        self._create_set()
        self._init_model()
        self._set_variable()
        self._set_constraint()
        self._set_objective()
        start_time = time.perf_counter()
        status = self._optimize_model()
        print(f"solve time: {time.perf_counter() - start_time:.3f} seconds")
        return status


if __name__ == "__main__":
    # Q2 planning data. Parameters not supplied retain their example values.
    ormodel = ORToolModelService(
        q={
            ("A", 1): 10, ("A", 2): 12, ("A", 3): 8,
            ("B", 1): 8, ("B", 2): 10, ("B", 3): 7,
            ("C", 1): 6, ("C", 2): 7, ("C", 3): 7,
        },
        t={
            (1, 1): 30, (2, 1): 25,
            (1, 2): 15, (2, 2): 25,
            (1, 3): 30, (2, 3): 10,
        },
        a={("A", 1): 2, ("A", 2): 3, ("B", 1): 4, ("B", 2): 2, ("C", 1): 3},
        p={"A": 20, "B": 20, "C": 20},
        c={1: 4, 2: 3},
        M=15,  # Maximum units on any line-day: 30 hours / 2 hours per unit.
        L={1: 2, 2: 2},
        U=3,
        b={"A": 100, "B": 80, "C": 60},
        h={"A": 5, "B": 4, "C": 3},
        g={"A": 0, "B": 0, "C": 0},
        w={"A": 0, "B": 0, "C": 0},
    )
    ormodel.solve()
