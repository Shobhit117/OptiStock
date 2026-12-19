from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from opti_stock import (
    DiscreteDistribution,
    FIFODepletionPolicy,
    InventorySimulator,
    NewsvendorPolicy,
    PrecomputedPolicy,
    QuantilePolicy,
    ShelfLifeDepletionPolicy,
    simulate_inventory,
)


def test_moq_modes_and_case_packs_constrain_orders_not_targets():
    # Target inventory stays fixed at 10; initial_inventory=10, lead_time=1:
    # Day 1: inv_pos=10, demand=3 -> order=0, close=7
    # Day 2: inv_pos=7 -> raw deficit = 10 - 7 = 3 (< MOQ=6). Demand=4 -> close depends on moq_mode!
    df = pd.DataFrame(
        {
            "item_id": ["sku_1"] * 5,
            "day": [1, 2, 3, 4, 5],
            "target_t_plus_0": [3, 4, 2, 1, 2],
            "target_inventory": [10, 10, 10, 10, 10],
        }
    )

    # 1. moq_mode="top_up" (default: 0 or >= MOQ by bumping 0 < raw < MOQ up to MOQ, then ceil to case_pack=4 -> 8):
    res_top = simulate_inventory(
        df,
        ts_id_cols=["item_id"],
        period_col="day",
        lead_time=1,
        cycle_time=1,
        policy=PrecomputedPolicy(),
        initial_inventory=10,
        min_order_qty=6,
        case_pack=4,
        moq_mode="top_up",
    )
    tr_top = res_top.trajectory_df
    assert tr_top["target_inventory"].tolist() == [10, 10, 10, 10, 10]  # target untouched!
    # Day 1: raw=0 -> 0; Day 2: inv_pos=7, raw=3 -> bumped to 6 -> case_pack 4 => 8!
    # Day 3: arrival=8, oh=3+8=11, inv_pos=11, raw=-1 -> 0!
    assert tr_top["order_placed"].tolist()[:3] == [0, 8, 0]
    for q in tr_top["order_placed"]:
        assert q == 0 or (q >= 6 and q % 4 == 0)

    # 2. moq_mode="skip" (0 or >= MOQ by waiting until deficit >= MOQ):
    res_skip = simulate_inventory(
        df,
        ts_id_cols=["item_id"],
        period_col="day",
        lead_time=1,
        cycle_time=1,
        policy=PrecomputedPolicy(),
        initial_inventory=10,
        min_order_qty=6,
        case_pack=4,
        moq_mode="skip",
    )
    tr_skip = res_skip.trajectory_df
    assert tr_skip["target_inventory"].tolist() == [10, 10, 10, 10, 10]
    # Day 1: inv_pos=10, raw=0 -> 0 (close=7)
    # Day 2: inv_pos=7, raw=3 < 6 -> SKIP -> 0! (demand=4 -> close=3)
    # Day 3: inv_pos=3, raw=7 >= 6 -> ceil to case_pack 4 => 8!
    assert tr_skip["order_placed"].tolist()[:3] == [0, 0, 8]
    for q in tr_skip["order_placed"]:
        assert q == 0 or (q >= 6 and q % 4 == 0)

    # 3. moq_mode="always" (hard floor >= MOQ on every review period, rounded to case_pack=4 -> 8):
    res_always = simulate_inventory(
        df,
        ts_id_cols=["item_id"],
        period_col="day",
        lead_time=1,
        cycle_time=2,
        policy=PrecomputedPolicy(),
        initial_inventory=10,
        min_order_qty=6,
        case_pack=4,
        moq_mode="always",
    )
    tr_alw = res_always.trajectory_df
    # Review days are idx 0, 2, 4 (days 1, 3, 5); non-review days idx 1, 3 place 0:
    assert tr_alw["order_placed"].tolist() == [8, 0, 8, 0, 8]

    # 4. case_pack_rounding ("nearest" vs "floor") without MOQ:
    df_pack = pd.DataFrame(
        {
            "item_id": ["sku_p"] * 3,
            "day": [1, 2, 3],
            "target_t_plus_0": [2, 3, 0],
            "target_inventory": [10, 10, 10],
        }
    )
    res_near = simulate_inventory(
        df_pack,
        ts_id_cols=["item_id"],
        period_col="day",
        lead_time=1,
        policy="precomputed",
        initial_inventory=10,
        case_pack=6,
        case_pack_rounding="nearest",
    )
    # Day 1: raw=0 -> 0 (close=8); Day 2: raw=2 (<3) -> nearest multiple of 6 is 0! (close=5);
    # Day 3: raw=5 (>=3) -> nearest multiple of 6 is 6!
    assert res_near.trajectory_df["order_placed"].tolist() == [0, 0, 6]

    with pytest.raises(ValueError, match="Conflicting 'case_pack'"):
        simulate_inventory(df_pack, ts_id_cols=["item_id"], policy="precomputed", case_pack=6, order_multiple=12)


def test_pipeline_budget_enforced_on_on_hand_plus_in_transit_with_moq_and_case_packs():
    # Two stores (CA_1, TX_1), 3 SKUs per store across 8 days, lead_time = 2 (so in_transit is active!).
    # Targets + MOQ=6 + case_pack=6 would easily exceed budget if pipeline (on_hand + in_transit)
    # were not enforced dynamically on every period.
    rows = []
    d_low = DiscreteDistribution.from_parametric("poisson", (3.0, 0))
    d_high = DiscreteDistribution.from_parametric("poisson", (6.0, 0))
    for st, b_cap in [("CA_1", 130.0), ("TX_1", 95.0)]:
        for sku_i, (distr, sp, pc, sh) in enumerate(
            [
                (d_high, 18.0, 5.0, 4.0),  # high margin-to-cost ratio
                (d_low, 9.0, 5.0, 1.0),    # medium margin
                (d_low, 6.0, 5.0, 0.2),    # low margin
            ]
        ):
            for day in range(1, 9):
                rows.append(
                    {
                        "store_id": st,
                        "item_id": f"{st}_sku_{sku_i}",
                        "day": day,
                        "target_t_plus_0": (day + sku_i) % 5,
                        "demand_distribution": distr,
                        "sell_price": sp,
                        "purchase_cost": pc,
                        "shortage_penalty": sh,
                        "salvage_value": 0.0,
                    }
                )
    panel = pd.DataFrame(rows)
    budgets = {"CA_1": 130.0, "TX_1": 95.0}

    # Test with NewsvendorPolicy AND strict MOQ=6 + case_pack=6 + initial_inventory=0 + lead_time=2:
    res = simulate_inventory(
        panel,
        ts_id_cols=["store_id", "item_id"],
        period_col="day",
        lead_time=2,
        cycle_time=1,
        policy=NewsvendorPolicy(budget=budgets),
        initial_inventory="zero",
        min_order_qty=6,
        case_pack=6,
        n_mc_simulations=10,
    )
    traj = res.trajectory_df
    assert "pipeline_value" in traj.columns

    for (st, _day), g in traj.groupby(["store_id", "day"], observed=True):
        # Total pipeline inventory after ordering = on_hand_before_demand + in_transit_end:
        pipe_val = float(
            np.sum(
                (g["on_hand_before_demand"].to_numpy() + g["in_transit_end"].to_numpy())
                * g["purchase_cost"].to_numpy()
            )
        )
        assert np.isclose(pipe_val, float(g["pipeline_value"].sum()), atol=1e-3)
        assert pipe_val <= budgets[st] + 1e-6, f"Pipeline value {pipe_val} exceeded budget {budgets[st]} on {st}"

        # Every individual order still obeys MOQ=6 and case_pack=6!
        for q in g["order_placed"].to_numpy():
            assert q == 0 or (q >= 6 and q % 6 == 0)

    # Also verify over-stocked carry-over item blocks new orders when pipeline already consumes budget:
    df_carry = pd.DataFrame(
        {
            "item_id": ["overstocked", "overstocked", "starved", "starved"],
            "day": [1, 2, 1, 2],
            "target_t_plus_0": [0, 0, 5, 5],
            "target_inventory": [4, 4, 10, 10],
            "purchase_cost": [10.0, 10.0, 10.0, 10.0],
            "sell_price": [15.0, 15.0, 20.0, 20.0],
            "shortage_penalty": [1.0, 1.0, 2.0, 2.0],
        }
    )
    # Sorted item order is ["overstocked", "starved"]. Initial inventory = [10, 0] -> $100 already tied up!
    # With pipeline budget = $120, only $20 (2 units) Open-To-Buy remains on Day 1 for "starved" (not 10 units!):
    res_carry = simulate_inventory(
        df_carry,
        ts_id_cols=["item_id"],
        period_col="day",
        lead_time=2,
        policy="precomputed",
        budget=120.0,
        initial_inventory=np.array([10, 0]),
    )
    tr_c = res_carry.trajectory_df
    day1_orders = dict(zip(tr_c[tr_c["day"] == 1]["item_id"], tr_c[tr_c["day"] == 1]["order_placed"]))
    assert day1_orders["overstocked"] == 0
    assert day1_orders["starved"] == 2
    for _day, g in tr_c.groupby("day"):
        assert float(g["pipeline_value"].sum()) <= 120.0 + 1e-6


def test_shelf_life_fifo_exact_expiration_mass_balance_and_pnl():
    # 1. Shelf life = 1 period (daily fresh bakery): all unsold units at end of each day expire!
    df_sl1 = pd.DataFrame(
        {
            "item_id": ["bread"] * 3,
            "day": [1, 2, 3],
            "target_t_plus_0": [6, 12, 4],
            "target_inventory": [10, 10, 10],
            "sell_price": [5.0, 5.0, 5.0],
            "purchase_cost": [2.0, 2.0, 2.0],
            "shortage_penalty": [1.0, 1.0, 1.0],
            "salvage_value": [0.5, 0.5, 0.5],
        }
    )
    res_sl1 = simulate_inventory(
        df_sl1,
        ts_id_cols=["item_id"],
        period_col="day",
        lead_time=0,
        policy="precomputed",
        initial_inventory=10,
        shelf_life=1,
    )
    tr1 = res_sl1.trajectory_df
    # Day 1: oh=10, demand=6 -> sold=6, expired=4, closing=0
    # Day 2: opening=0, order=10 (lt=0 -> oh=10), demand=12 -> sold=10, lost=2, expired=0, closing=0
    # Day 3: opening=0, order=10 (lt=0 -> oh=10), demand=4 -> sold=4, expired=6, closing=0
    assert tr1["sold"].tolist() == [6, 10, 4]
    assert tr1["expired"].tolist() == [4, 0, 6]
    assert tr1["closing_inv"].tolist() == [0, 0, 0]
    assert int(res_sl1.summary_df["total_expired"].iloc[0]) == 10
    # Spoilage cost = expired * (purchase_cost - salvage_value) = 10 * (2.0 - 0.5) = 15.0:
    assert np.isclose(float(res_sl1.summary_df["total_spoilage_cost"].iloc[0]), 15.0)
    # Exact accrual accounting identity:
    np.testing.assert_allclose(
        tr1["accrual_profit"],
        tr1["revenue"] - tr1["cogs_sold"] - tr1["holding_cost"] - tr1["shortage_cost"] - tr1["spoilage_cost"],
        atol=1e-6,
    )

    # 2. Shelf life = 2 periods with FIFO rotation vs stagnant stock:
    # Start with 6 units (life=2). Day 1 demand=4 -> leaves 2 units (life->1).
    # Day 2 arrival=6 (life=2), total oh=8 (2 old + 6 fresh). Day 2 demand=3 -> FIFO sells all 2 old + 1 fresh -> 0 expire!
    df_fifo = pd.DataFrame(
        {
            "item_id": ["milk"] * 3,
            "day": [1, 2, 3],
            "target_t_plus_0": [4, 3, 0],
            "target_inventory": [8, 8, 0],
        }
    )
    res_fifo = simulate_inventory(
        df_fifo,
        ts_id_cols=["item_id"],
        period_col="day",
        lead_time=1,
        policy="precomputed",
        initial_inventory=6,
        shelf_life=2,
    )
    tr_f = res_fifo.trajectory_df
    # Day 1: oh=6, order=2 (arrives Day 2), sold=4, exp=0, close=2 (life=1)
    # Day 2: open=2, arr=2 -> oh=4 [2 old, 2 fresh], inv_pos=4, order=4 (arrives Day 3), demand=3 -> FIFO sells 2 old + 1 fresh -> exp=0! close=1 (life=1)
    # Day 3: open=1 (life=1), arr=4 (life=2) -> oh=5, demand=0 -> 1 old unit expires at end of Day 3! close=4
    assert tr_f["expired"].tolist() == [0, 0, 1]
    assert tr_f["closing_inv"].tolist() == [2, 1, 4]
    np.testing.assert_array_equal(
        tr_f["on_hand_before_demand"],
        tr_f["sold"] + tr_f["expired"] + tr_f["closing_inv"],
    )


def test_custom_pluggable_shelf_life_depletion_policy_hook():
    """
    Verify users can implement their own custom depletion policy (e.g. freshest-first shopper
    picking) via ShelfLifeDepletionPolicy or a plain callable without modifying library code.
    """

    class FreshestFirstShopperPolicy(ShelfLifeDepletionPolicy):
        policy_name = "freshest_first"

        def deplete(self, cohorts: np.ndarray, needed: int | float) -> int | float:
            rem = needed
            sold = cohorts.dtype.type(0)
            for a in range(len(cohorts) - 1, -1, -1):
                avail = cohorts[a]
                if avail <= 0:
                    continue
                take = rem if avail >= rem else avail
                cohorts[a] = avail - take
                sold = sold + take
                rem = rem - take
                if rem <= 0:
                    break
            return sold

    df = pd.DataFrame(
        {
            "item_id": ["yogurt"] * 4,
            "day": [1, 2, 3, 4],
            "target_t_plus_0": [3, 3, 3, 3],
            "target_inventory": [8, 8, 8, 8],
        }
    )

    res_default_fifo = simulate_inventory(
        df,
        ts_id_cols=["item_id"],
        period_col="day",
        lead_time=1,
        policy="precomputed",
        initial_inventory=6,
        shelf_life=2,
        shelf_life_policy=FIFODepletionPolicy(),
        n_mc_simulations=5,
    )
    res_custom_lifo = simulate_inventory(
        df,
        ts_id_cols=["item_id"],
        period_col="day",
        lead_time=1,
        policy="precomputed",
        initial_inventory=6,
        shelf_life=2,
        shelf_life_policy=FreshestFirstShopperPolicy(),
        n_mc_simulations=5,
    )
    # Also test plain callable hook:
    res_callable = simulate_inventory(
        df,
        ts_id_cols=["item_id"],
        period_col="day",
        lead_time=1,
        policy="precomputed",
        initial_inventory=6,
        shelf_life=2,
        shelf_life_policy=lambda cohorts, needed: FreshestFirstShopperPolicy().deplete(cohorts, needed),
    )

    # Under steady demand=3/day with shelf_life=2, FIFO rotates old stock out with 0 waste,
    # whereas freshest-first shopper picking leaves older cohorts behind to expire!
    assert int(res_default_fifo.summary_df["total_expired"].iloc[0]) == 0
    assert int(res_custom_lifo.summary_df["total_expired"].iloc[0]) > 0
    pd.testing.assert_frame_equal(res_custom_lifo.trajectory_df, res_callable.trajectory_df)
    assert "total_expired" in set(res_custom_lifo.mc_summary_df["metric"])
