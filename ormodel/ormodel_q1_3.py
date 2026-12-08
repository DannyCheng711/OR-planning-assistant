from ortools.linear_solver import pywraplp
import time


class ORToolModelService:
    def __init__(self, q, t, a, c, M, L, U, b, h, g, w):
        # Daily demand and line capacity
        self.q = q
        self.t = t

        # Processing time, setup cost, and product limits
        self.a = a
        self.c = c
        self.M = M
        self.L = L
        self.U = U

        # Daily backlog and inventory costs and initial conditions
        self.b = b # backlog cost
        self.h = h # holding cost 
        self.g = g # initial inventory
        self.w = w # intventory backlog

    def _create_set(self):
        print("creating sets started ...")
        self.I = {i for i, d in self.q} # q has d index now
        self.K = {k for k, d in self.t} # t has d index now
        self.D = sorted({d for i, d in self.q})
        self.F = set(self.a)

        self.k_by_i = {i: [] for i in self.I}
        self.i_by_k = {k: [] for k in self.K}
        for i, k in sorted(self.F):
            self.k_by_i[i].append(k)
            self.i_by_k[k].append(i)

        print("creating sets finished ...")

    def _init_model(self):
        self.solver = pywraplp.Solver.CreateSolver("SAT_INTEGER_PROGRAMMING")
        if self.solver is None:
            raise RuntimeError("The SAT_INTEGER_PROGRAMMING solver is unavailable.")

    def _set_variable(self):
        print("setting variables started ...")
        self.x = {} 
        self.y = {}  
        self.u = {}
        self.z = {} # baklog
        self.v = {} # invetory
        infinity = self.solver.infinity()

        # x[i, k, d]: units of product i produced on line k at day d
        # y[i, k]: 1 if product i is produced on line k
        for i, k in sorted(self.F):
            self.y[i, k] = self.solver.BoolVar(f"y_{i}_{k}")
            for d in self.D:
                self.x[i, k, d] = self.solver.IntVar(0, infinity, f"x_{i}_{k}_{d}")

        # u[i] is 1 if product i is produced next week.
        # z[i, 0] is initial backlog, z[i, d] is backlog at day d 
        # v[i, 0] is initial inventory, v[i, d] is inventory at day d
        for i in sorted(self.I):
            self.u[i] = self.solver.BoolVar(f"u_{i}")
            self.z[i, 0] = self.solver.IntVar(0, infinity, f"z_{i}_0")
            self.v[i, 0] = self.solver.IntVar(0, infinity, f"v_{i}_0")
            for d in self.D:
                self.z[i, d] = self.solver.IntVar(0, infinity, f"z_{i}_{d}")
                self.v[i, d] = self.solver.IntVar(0, infinity, f"v_{i}_{d}")

        print("setting variables finished ...")

    def _set_constraint(self):
        print("setting constraints started ...")

        # C1: Daily capacity on each line
        for k in sorted(self.K):
            for d in self.D:
                used_capacity = self.solver.Sum(
                    self.a[i, k] * self.x[i, k, d] for i in self.i_by_k[k]
                )
                self.solver.Add(used_capacity <= self.t[k, d], f"C1_{k}_{d}")

        # C2: Inventory and backlog balance across days
        for i in sorted(self.I):
            for d in self.D:
                production = self.solver.Sum(self.x[i, k, d] for k in self.k_by_i[i])
                self.solver.Add(
                    self.v[i, d - 1] + production + self.z[i, d] == self.q[i, d] + self.z[i, d - 1] + self.v[i, d], f"C2_{i}_{d}",
                )

        # C3: Daily production requires a setup for the product-line pair.
        for i, k in sorted(self.F):
            for d in self.D:
                self.solver.Add(self.x[i, k, d] <= self.M * self.y[i, k], f"C3_{i}_{k}_{d}")

        # C4: A setup requires at least one unit of production over the horizon.
        for i, k in sorted(self.F):
            production = self.solver.Sum(self.x[i, k, d] for d in self.D)
            self.solver.Add(self.y[i, k] <= production, f"C4_{i}_{k}")

        # C5: Limit distinct products set up on each line over the horizon.
        for k in sorted(self.K):
            setups = self.solver.Sum(self.y[i, k] for i in self.i_by_k[k])
            self.solver.Add(setups <= self.L[k], f"C5_{k}")

        # C6: A line setup requires the product to be selected.
        for i, k in sorted(self.F):
            self.solver.Add(self.y[i, k] <= self.u[i], f"C6_{i}_{k}")

        # C7: A selected product needs a setup on at least one line.
        for i in sorted(self.I):
            setups = self.solver.Sum(self.y[i, k] for k in self.k_by_i[i])
            self.solver.Add(self.u[i] <= setups, f"C7_{i}")

        # C8: Count each selected product once across all lines.
        self.solver.Add(
            self.solver.Sum(self.u.values()) <= self.U, "C8"
        )

        # C9: Set initial inventory.
        for i in sorted(self.I):
            self.solver.Add(self.v[i, 0] == self.g[i], f"C9_{i}")

        # C10: Set initial backlog.
        for i in sorted(self.I):
            self.solver.Add(self.z[i, 0] == self.w[i], f"C10_{i}")

        print("setting constraints finished ...")

    def _set_objective(self):
        # Charge setups once per pair and backlog and inventory at each day's end.
        setup_cost = self.solver.Sum(self.c[k] * self.y[i, k] for i, k in self.y)
        backlog_cost = self.solver.Sum(self.b[i] * self.z[i, d] for i in self.I for d in self.D)
        inventory_cost = self.solver.Sum(self.h[i] * self.v[i, d] for i in self.I for d in self.D)
        self.solver.Minimize(setup_cost + backlog_cost + inventory_cost)

    def _optimize_model(self):
        print("solving model started ...")
        self.solver.SetTimeLimit(100_000)  # milliseconds
        status = self.solver.Solve()
        print("solving model finished ...")

        if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            if status == pywraplp.Solver.OPTIMAL:
                print("Optimal solution found")
            else: 
                print("Feasible solution found")

            print(f"obj: {self.solver.Objective().Value():g}")

            for d in self.D:
                print(f"Day {d}")
                # print x
                for i, k in sorted(self.F):
                    quantity = round(self.x[i, k, d].solution_value())
                    if quantity > 0:
                        print(f"  x[{i}, {k}, {d}]: {quantity}")
                # print z and v
                for i in sorted(self.I):
                    backlog = round(self.z[i, d].solution_value())
                    inventory = round(self.v[i, d].solution_value())
                    print(f"  {i}: z={backlog}, v={inventory}")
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
    # Q1-3 example data for the three-day planning horizon.
    # Product IDs: 1 = A, 2 = B, 3 = C.
    ormodel = ORToolModelService(
        q={
            (1, 1): 10, (1, 2): 12, (1, 3): 8,
            (2, 1): 8, (2, 2): 10, (2, 3): 7,
            (3, 1): 6, (3, 2): 7, (3, 3): 7,
        },
        t={
            (1, 1): 30, (2, 1): 25,
            (1, 2): 15, (2, 2): 25,
            (1, 3): 30, (2, 3): 10,
        },
        a={(1, 1): 2, (1, 2): 3, (2, 1): 4, (2, 2): 2, (3, 1): 3},  # Q1-2 hours per unit
        c={1: 200, 2: 150},  # Q1-2 setup costs
        M=1e4,  # User-specified Big-M. The tight shared bound is 15 units per line-day.
        L={1: 2, 2: 2},  # maximum distinct products on each line
        U=2,  # factory-wide product limit
        b={1: 100, 2: 80, 3: 60},
        h={1: 5, 2: 4, 3: 3},
        g={1: 5, 2: 3, 3: 0},  # initial inventory
        w={1: 0, 2: 0, 3: 0},  # initial backlog
    )
    ormodel.solve()
