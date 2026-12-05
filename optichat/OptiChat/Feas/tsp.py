import pyomo.environ as pyo
from pyomo.core.expr.numeric_expr import LinearExpression


class TSPModelService:
    def __init__(self, n, dij, depot=1):
        self.n = n
        self.dij = dij
        self.depot = depot

    def _create_set(self):
        model = self.model
        model.N = pyo.RangeSet(self.n, doc="Cities")
        model.A = pyo.Set(dimen=2, initialize=list(self.dij), doc="Allowed directed arcs")
        model.C = pyo.Set(
            initialize=[i for i in model.N if i != self.depot],
            doc="Cities other than the starting city",
        )

        self.outgoing = {i: [] for i in model.N}
        self.incoming = {i: [] for i in model.N}
        for i, j in model.A:
            self.outgoing[i].append(j)
            self.incoming[j].append(i)

    def _create_param(self):
        self.model.dij = pyo.Param(
            self.model.A, initialize=self.dij, mutable=True, doc="Arc travel time"
        )

    def _set_variable(self):
        model = self.model
        model.x = pyo.Var(model.A, domain=pyo.Binary, doc="Whether an arc is used")
        model.u = pyo.Var(
            model.C, domain=pyo.NonNegativeReals, bounds=(1, self.n - 1),
            doc="Visit order after leaving the starting city",
        )

    def _set_constraint(self):
        model = self.model

        # Constraint 1: leave each city exactly once.
        model.outbound = pyo.Constraint(model.N)
        for i in model.N:
            # Keep an empty sum symbolic so Pyomo can represent 0 == 1.
            outgoing = sum((model.x[i, j] for j in self.outgoing[i]), LinearExpression())
            model.outbound[i] = (
                outgoing == 1
            )

        # Constraint 2: enter each city exactly once.
        model.inbound = pyo.Constraint(model.N)
        for j in model.N:
            incoming = sum((model.x[i, j] for i in self.incoming[j]), LinearExpression())
            model.inbound[j] = (
                incoming == 1
            )

        # Constraint 3: MTZ ordering eliminates cycles that exclude the depot.
        model.subtour = pyo.Constraint(model.A)
        for i, j in model.A:
            if i == self.depot or j == self.depot:
                continue
            model.subtour[i, j] = (
                model.u[i] + 1 <= model.u[j] + (self.n - 1) * (1 - model.x[i, j])
            )

    def _set_objective(self):
        model = self.model
        model.obj = pyo.Objective(
            expr=sum(model.dij[i, j] * model.x[i, j] for i, j in model.A),
            sense=pyo.minimize,
            doc="Total tour travel time",
        )

    def build(self):
        self.model = pyo.ConcreteModel(name="TSP")
        self._create_set()
        self._create_param()
        self._set_variable()
        self._set_constraint()
        self._set_objective()
        return self.model


# OptiChat loads the module-level Pyomo model and handles the solve.
model = TSPModelService(
    n=4,
    dij={
        (1, 2): 2.000, (1, 3): 1.768,
        (2, 1): 2.000, (2, 4): 2.348,
        (3, 1): 1.768, (3, 4): 1.808,
        (4, 2): 2.348, (4, 3): 1.808,
    },
).build()
