from __future__ import annotations

import math

import numpy as np
import pytest

import gamspy as gp
from gamspy.exceptions import ValidationError
from gamspy.formulations.sddp import SDDP

pytestmark = [pytest.mark.unit, pytest.mark.requires_license]


@pytest.fixture
def clearlake_with_limited_imports(clearlake):
    c = clearlake
    # Normal ClearLake inflows remain feasible; an extreme drought will not.
    c.imp.up[c.t] = 50.0
    c.sddp.add_state(variable=c.lev, initial_state=100.0)
    c.sddp.set_noise(
        parameter=c.precip,
        scenario_data=c.scenarios,
        probabilities=c.probabilities,
    )
    c.sddp.build(stage_cost=c.cost)
    return c


def test_backward_infeasibility_can_make_initial_stage_infeasible(
    clearlake_with_limited_imports,
):
    c = clearlake_with_limited_imports
    c.sddp._stage_scenario_noise["feb", "s1"] = -1000.0

    with pytest.raises(ValidationError) as error:
        c.sddp.train(n_iter=1)

    message = str(error.value)
    assert "initial stage 'jan', iteration 'iteration1', scenario 's1'" in message
    assert "ModelStat=Infeasible" in message
    assert c.sddp.active_stage.toList() == ["jan"]
    assert c.sddp._active_cut_iteration_set.toList() == []
    assert ("iteration1", "lo") not in c.sddp._convergence_metrics.toDict()


def test_backward_and_forward_recover_from_infeasible_stock(container, tmp_path):
    init_stock = 5
    m = container
    stages = gp.Set(m, "stages", records=["s1", "s2", "s3"])
    sddp_model = SDDP(m, stage_set=stages, n_trials=2, verbose=False)
    active = sddp_model.active_stage

    stock = gp.Variable(m, "stock", domain=stages, type="positive")
    stock.lo[stages] = 1
    stock.up[stages] = init_stock

    purchase = gp.Variable(m, "purchase", type="positive")
    purchase.up[...] = 1

    demand = gp.Parameter(m, "demand")
    cost = gp.Variable(m, "cost")

    # SDDP fixes stock["s3"] to init_stock as the incoming state at s1.
    carry_initial_stock = gp.Equation(m, "carry_initial_stock")
    carry_initial_stock[...].where[active["s1"]] = stock["s1"] + demand <= stock["s3"]

    carry_remaining_stock = gp.Equation(m, "carry_remaining_stock")
    carry_remaining_stock[...].where[active["s2"]] = stock["s2"] + demand <= stock["s1"]

    meet_demand = gp.Equation(m, "meet_demand")
    meet_demand[...].where[active["s3"]] = stock["s2"] + purchase >= demand

    carry_cost = gp.Equation(m, "carry_cost")
    carry_cost[...] = cost == (
        stock["s1"].where[active["s1"]] + stock["s2"].where[active["s2"]]
    )

    sddp_model.add_state(stock, initial_state=init_stock)
    sddp_model.set_noise(demand, np.array([[1.0], [1.0], [4.0]]))
    sddp_model.build(stage_cost=cost)

    # In the backward pass, s3 tries stock 1 and 5, while s2 tries 4 and 5.
    sddp_model._states[0].trial_values["trial1", "s1"] = 4.0
    result = sddp_model.train(n_iter=1)

    assert result.iterations_run == 1
    assert sddp_model._skip_cut_rows.toList() == [("iteration1", "trial1", "s2")]
    assert math.isclose(result.lower_bound, 7.0, rel_tol=1e-9)
    assert math.isclose(result.upper_bound, 7.0, rel_tol=1e-9)

    path = str(tmp_path / "stock.sddp")
    sddp_model.save(path)
    loaded = SDDP.load(path)
    with loaded.container:
        decision = loaded.policy("s1", state=init_stock, noise=1.0)
        assert math.isclose(decision.decisions["stock"], 4.0, rel_tol=1e-9)
        simulation = loaded.simulate(n_paths=1)
        assert math.isclose(simulation.total_cost.iloc[0], 7.0, rel_tol=1e-9)


def test_forward_recovery_propagates_back_over_several_stages(container):
    # A store must cover an order book at s4, buying at most 2 units there.
    # Stock can only go down and the order book can only go up, so with 10
    # units ordered, s1 to s3 must each end with at least 8 units in stock.
    # Holding stock costs 1 per unit and stage: the optimal cost is 8 + 8 + 8.
    m = container
    stages = gp.Set(m, "stages", records=["s1", "s2", "s3", "s4"])
    sddp_model = SDDP(m, stage_set=stages, n_trials=2, verbose=False)
    active = sddp_model.active_stage

    stock = gp.Variable(m, "stock", domain=stages, type="positive")
    stock.up[stages] = 10

    orders = gp.Variable(m, "orders", domain=stages, type="positive")
    orders.up[stages] = 10

    purchase = gp.Variable(m, "purchase", type="positive")
    purchase.up[...] = 2

    demand = gp.Parameter(m, "demand")
    cost = gp.Variable(m, "cost")

    carry_stock = gp.Equation(m, "carry_stock", domain=stages)
    carry_stock[stages].where[active[stages]] = (
        stock[stages] + demand <= stock[stages.lag(1, "circular")]
    )

    keep_orders = gp.Equation(m, "keep_orders", domain=stages)
    keep_orders[stages].where[active[stages]] = (
        orders[stages] >= orders[stages.lag(1, "circular")]
    )

    deliver = gp.Equation(m, "deliver")
    deliver[...].where[active["s4"]] = orders["s3"] <= stock["s3"] + purchase

    holding_cost = gp.Equation(m, "holding_cost")
    holding_cost[...] = cost == gp.Sum(stages.where[active[stages]], stock[stages])

    sddp_model.add_state(stock, initial_state=10)
    sddp_model.add_state(orders, initial_state=10)
    sddp_model.set_noise(demand, np.zeros((4, 1)))
    sddp_model.build(stage_cost=cost)

    # The initial trial grid pairs low stock with few orders and high stock
    # with many orders, so the first backward pass never sees the infeasible
    # combination. The first forward pass then empties the stock at s1 and
    # fails at s4. A feasibility cut on s3 alone leaves s3 infeasible, so
    # recovery has to reach back to s1 before the sampled path is feasible.
    result = sddp_model.train(n_iter=10)

    assert math.isclose(result.lower_bound, 24.0, rel_tol=1e-6)
    simulation = sddp_model.simulate(n_paths=3)
    assert np.allclose(simulation.total_cost.to_numpy(), 24.0, rtol=1e-6)


def test_initial_stage_rejects_infeasible_scenario(clearlake_with_limited_imports):
    c = clearlake_with_limited_imports
    c.sddp._stage_scenario_noise["jan", "s1"] = -1000.0

    with pytest.raises(ValidationError) as error:
        c.sddp.train(n_iter=1)

    message = str(error.value)
    assert "initial stage 'jan', iteration 'iteration1', scenario 's1'" in message
    assert "ModelStat=Infeasible" in message
    assert ("iteration1", "lo") not in c.sddp._convergence_metrics.toDict()
    assert c.sddp._active_cut_iteration_set.toList() == []


def test_forward_infeasibility_can_make_initial_stage_infeasible(
    clearlake_with_limited_imports, monkeypatch
):
    c = clearlake_with_limited_imports
    original_solve = c.sddp._gp_model.solve

    # Only forward solves get the drought; earlier passes keep normal inflows.
    def solve_with_forward_drought(options, scenario, **kwargs):
        if scenario is c.sddp._forward_scenario_dict:
            c.sddp._forward_noise[...] = -1000.0
        return original_solve(options=options, scenario=scenario, **kwargs)

    monkeypatch.setattr(c.sddp._gp_model, "solve", solve_with_forward_drought)
    with pytest.raises(ValidationError) as error:
        c.sddp.train(n_iter=1)

    message = str(error.value)
    assert "initial stage 'jan', iteration 'iteration1'" in message
    assert "ModelStat=Infeasible" in message
    assert c.sddp.active_stage.toList() == ["jan"]
    assert ("iteration1", "lo") not in c.sddp._convergence_metrics.toDict()
    assert ("iteration1", "up") not in c.sddp._convergence_metrics.toDict()
    assert c.sddp._active_cut_iteration_set.toList() == []


def test_simulation_rejects_infeasible_path(clearlake_with_limited_imports):
    c = clearlake_with_limited_imports
    c.sddp.train(n_iter=2)
    # Every sampled February scenario is infeasible, regardless of the seed.
    c.sddp._stage_scenario_noise["feb", ...] = -1000.0

    with pytest.raises(ValidationError) as error:
        c.sddp.simulate(n_paths=2, seed=7)

    message = str(error.value)
    assert "simulation stage 'feb', path 'p1'" in message
    assert "ModelStat=Infeasible" in message
    assert c.sddp.active_stage.toList() == ["feb"]


def test_policy_failure_restores_bounds(clearlake_with_limited_imports):
    c = clearlake_with_limited_imports
    c.sddp.train(n_iter=2)
    baseline = c.sddp.policy("feb", state=100.0, noise=50.0)

    with pytest.raises(ValidationError) as error:
        c.sddp.policy("feb", state=100.0, noise=-1000.0)

    message = str(error.value)
    assert "policy stage 'feb'" in message
    assert "ModelStat=Infeasible" in message

    decision = c.sddp.policy("feb", state=100.0, noise=50.0)
    assert decision.approx_cost_to_go == pytest.approx(baseline.approx_cost_to_go)
