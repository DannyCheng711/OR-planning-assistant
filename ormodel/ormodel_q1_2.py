from ortools.linear_solver import pywraplp
import time


class ORToolModelService:
    def __init__(self, q, t, a, p, c, M, L, U):
        # i-indexed parameters: demand and shortage penalty
        self.q = q  # demand
        self.p = p  # shortage penalty per unit

        # k-indexed parameters: capacity, activation cost, and activation limit
        self.t = t  # available processing time on each line
        self.c = c  # setup cost per product on each line
        self.L = L  # maximum distinct products on each line
        # ==================== Q1-2 ==================== 
        self.U = U  # maximum distinct products across all lines next week
        # ==================== Q1-2 ==================== 

        # The keys of a define the eligible pairs F.
        self.a = a  # processing time per unit of product i on line k
        self.M = M  # shared big-M upper bound for all eligible pairs

    def _create_set(self):
        print("creating sets started ...")
        self.I = set(self.q)  # product IDs from demand keys
        self.K = set(self.t)
        self.F = set(self.a)

        self.k_by_i = {i: [] for i in self.I}  # eligible lines by product
        self.i_by_k = {k: [] for k in self.K}  # eligible products by line
        for i, k in self.F:
            self.k_by_i[i].append(k)
            self.i_by_k[k].append(i)

        print("creating sets finished ...")

    def _init_model(self):
        print("initializing model started ...")
        self.solver = pywraplp.Solver.CreateSolver("SAT_INTEGER_PROGRAMMING")
        if self.solver is None:
            raise RuntimeError("The CP-SAT solver is unavailable.")
        print("initializing model finished ...")

    def _set_variable(self):
        print("setting variables started ...")
        self.x = {}
        self.s = {}
        self.y = {}
        self.u = {}
        infinity = self.solver.infinity()

        # x[i, k]: units of product i produced on line k
        # y[i, k]: 1 if product i is produced on line k
        for i, k in self.F:
            self.x[i, k] = self.solver.IntVar(0, infinity, f"x_{i}_{k}")
            self.y[i, k] = self.solver.BoolVar(f"y_{i}_{k}")

        # s[i]: units of unmet demand for product i
        for i in self.I:
            self.s[i] = self.solver.IntVar(0, infinity, f"s_{i}")
            # ==================== Q1-2 ==================== 
            #  u[i] is 1 if product i is produced next week.
            self.u[i] = self.solver.BoolVar(f"u_{i}")
            # ==================== Q1-2 ==================== 

        print("setting variables finished ...")

    def _set_constraint(self):
        print("setting constraints started ...")

        # Constraint 1: total processing time cannot exceed the line's capacity
        for k in self.K:
            used_capacity = self.solver.Sum(
                self.a[i, k] * self.x[i, k] for i in self.i_by_k[k]
            )
            self.solver.Add(used_capacity <= self.t[k], f"capacity_{k}")

        # Constraint 2: production plus shortage equals demand
        for i in self.I:
            allocated = self.solver.Sum(self.x[i, k] for k in self.k_by_i[i])
            self.solver.Add(allocated + self.s[i] == self.q[i], f"demand_{i}")

        # Constraint 3: a setup is active if and only if production is positive
        for i, k in self.F:
            self.solver.Add(self.y[i, k] <= self.x[i, k], f"link_lower_{i}_{k}")
            self.solver.Add(self.x[i, k] <= self.M * self.y[i, k], f"link_upper_{i}_{k}")

        # Constraint 4: limit the number of distinct products on each line
        for k in self.K:
            active_pairs = self.solver.Sum(self.y[i, k] for i in self.i_by_k[k])
            self.solver.Add(active_pairs <= self.L[k], f"activation_limit_{k}")

        # ==================== Q1-2 ==================== 
        # Constraint 6: a line setup requires the product to be selected.
        for i, k in self.F:
            self.solver.Add(self.y[i, k] <= self.u[i], f"C6_{i}_{k}")

        # Constraint 7: a selected product needs a setup on at least one line.
        for i in self.I:
            setups = self.solver.Sum(self.y[i, k] for k in self.k_by_i[i])
            self.solver.Add(self.u[i] <= setups, f"C7_{i}")

        # Constraint 8: count each selected product once across all lines.
        selected_products = self.solver.Sum(self.u[i] for i in self.I)
        self.solver.Add(selected_products <= self.U, "C8")
        # ==================== Q1-2 ==================== 

        print("setting constraints finished ...")

    def _set_objective(self):
        # Minimize per-unit shortage penalties and per-pair setup costs.
        shortage_cost = self.solver.Sum(self.p[i] * self.s[i] for i in self.I)
        setup_cost = self.solver.Sum(self.c[k] * self.y[i, k] for i, k in self.F)
        self.solver.Minimize(shortage_cost + setup_cost)

    def _optimize_model(self):
        print("solving model started ...")
        self.solver.SetTimeLimit(100_000)  # 100 seconds, in milliseconds
        status = self.solver.Solve()
        print("solving model finished ...")

        if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            if status == pywraplp.Solver.OPTIMAL:
                print("Optimal solution found")
            else: 
                print("Feasible solution found")

            print(f"obj: {self.solver.Objective().Value():g}")

            # Report production on active pairs and shortages for all products.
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

        start_time = time.perf_counter()  # measure elapsed wall-clock time
        status = self._optimize_model()
        print(f"solve time: {time.perf_counter() - start_time:.3f} seconds")
        
        return status


if __name__ == "__main__":
    # Example data for running the model directly.
    ormodel = ORToolModelService(
        q={1: 30, 2: 25, 3: 20},  # demand in units by product
        t={1: 80, 2: 60},  # available processing hours by line
        a={(1, 1): 2, (1, 2): 3, (2, 1): 4, (2, 2): 2, (3, 1): 3},  # hours per unit
        p={1: 100, 2: 80, 3: 60},  # shortage penalty per unit
        c={1: 200, 2: 150},  # setup cost per product on each line

        # Production tight bound: M[i, k] = min(q[i], floor(t[k] / a[i, k])).
        # For these data the bounds are 30, 20, 20, 25, 20 in the order of a.
        # A shared M can be any value >= 30; the tight shared choice is 30.
        M=1e3,
        L={1: 2, 2: 2},  # maximum distinct products on each line
        # ==================== Q1-2 ==================== 
        U=2,  # factory-wide product limit
        # ==================== Q1-2 ==================== 
    )
    ormodel.solve()
