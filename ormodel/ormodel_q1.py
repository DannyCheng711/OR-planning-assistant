from ortools.linear_solver import pywraplp
import time


class ORToolModelService:
    def __init__(self, q, t, a, p, c, M, L):
        # i-indexed parameters: demand and shortage penalty
        self.q = q
        self.p = p

        # k-indexed parameters: capacity, activation cost, and activation limit
        self.t = t
        self.c = c
        self.L = L

        # (i, k)-indexed parameters: capacity use per unit and big M
        # The keys of a define the eligible pairs F.
        self.a = a
        self.M = M

    def _create_set(self):
        print("creating sets started ...")
        self.I = set(self.q)
        self.K = set(self.t)
        self.F = set(self.a)

        self.k_by_i = {i: [] for i in self.I}
        self.i_by_k = {k: [] for k in self.K}
        for i, k in self.F:
            self.k_by_i[i].append(k)
            self.i_by_k[k].append(i)

        print("creating sets finished ...")

    def _init_model(self):
        print("initializing model started ...")
        self.solver = pywraplp.Solver.CreateSolver("SCIP")
        if self.solver is None:
            raise RuntimeError("The SCIP solver is unavailable.")
        print("initializing model finished ...")

    def _set_variable(self):
        print("setting variables started ...")
        self.x = {}
        self.s = {}
        self.y = {}
        infinity = self.solver.infinity()

        # x: allocated quantity, y: whether the pair is used
        for i, k in self.F:
            self.x[i, k] = self.solver.IntVar(0, infinity, f"x_{i}_{k}")
            self.y[i, k] = self.solver.BoolVar(f"y_{i}_{k}")

        # s: unmet demand
        for i in self.I:
            self.s[i] = self.solver.IntVar(0, infinity, f"s_{i}")

        print("setting variables finished ...")

    def _set_constraint(self):
        print("setting constraints started ...")

        # Constraint 1: capacity limit for each k
        for k in self.K:
            used_capacity = self.solver.Sum(
                self.a[i, k] * self.x[i, k] for i in self.i_by_k[k]
            )
            self.solver.Add(used_capacity <= self.t[k], f"capacity_{k}")

        # Constraint 2: allocated quantity plus shortage equals demand
        for i in self.I:
            allocated = self.solver.Sum(self.x[i, k] for k in self.k_by_i[i])
            self.solver.Add(allocated + self.s[i] == self.q[i], f"demand_{i}")

        # Constraint 3: a pair is active exactly when its allocation is positive
        for i, k in self.F:
            self.solver.Add(self.y[i, k] <= self.x[i, k], f"link_lower_{i}_{k}")
            self.solver.Add(
                self.x[i, k] <= self.M * self.y[i, k],
                f"link_upper_{i}_{k}",
            )

        # Constraint 4: limit the number of active pairs for each k
        for k in self.K:
            active_pairs = self.solver.Sum(self.y[i, k] for i in self.i_by_k[k])
            self.solver.Add(active_pairs <= self.L[k], f"activation_limit_{k}")

        print("setting constraints finished ...")

    def _set_objective(self):
        # Minimize shortage penalties and pair activation costs.
        shortage_cost = self.solver.Sum(self.p[i] * self.s[i] for i in self.I)
        activation_cost = self.solver.Sum(
            self.c[k] * self.y[i, k] for i, k in self.F
        )
        self.solver.Minimize(shortage_cost + activation_cost)

    def _optimize_model(self):
        print("solving model started ...")
        self.solver.SetTimeLimit(100_000)  # milliseconds
        status = self.solver.Solve()
        print("solving model finished ...")

        if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            print("Optimal solution found" if status == pywraplp.Solver.OPTIMAL
                  else "Feasible solution found")
            print(f"obj: {self.solver.Objective().Value():g}")
            for i, k in self.F:
                if self.y[i, k].solution_value() > 0.5:
                    print(f"x[{i}, {k}]: {round(self.x[i, k].solution_value())}")
            for i in self.I:
                print(f"s[{i}]: {round(self.s[i].solution_value())}")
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
    # Example data for running the model directly.
    ormodel = ORToolModelService(
        q={1: 30, 2: 25, 3:20}, # 產品需求量
        t={1: 80, 2: 60}, # 產線可用總工時
        a={(1, 1): 2, (1, 2): 3, (2, 1): 4, (2, 2): 2, (3, 1): 3}, # 產品在產線生產的工時
        p={1: 100, 2: 80, 3: 60},
        c={1: 200, 2: 150}, # setup 成本
        M= 100,
        L={1: 2, 2: 2}, # 產線最多可生產產品
    )
    ormodel.solve()
