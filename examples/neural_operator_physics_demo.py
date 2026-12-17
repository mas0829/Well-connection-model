"""Physics-constrained dual-domain neural operator bridge & loss minimization demo.

Demonstrates how ``pymrst.torch_physics`` pairs with a surrogate model:
  1. Generate a ground-truth 3D heterogeneous oil-water surrogate sample
     (active-cell & 3D tensor packing).
  2. Perturb the ground truth to simulate an unconstrained neural proxy output
     with out-of-bounds saturations and non-zero Darcy/mass-balance residuals.
  3. Apply feasibility projection (``[S_wc, 1 - S_or]``) and minimize
     ``L_mass+Darcy + L_Peaceman`` via exact sparse VJP gradients + L-BFGS-B.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymrst.ad import (
    TwoPhaseOilWaterModel,
    init_simple_adi_fluid,
    simple_schedule,
)
from pymrst.core import cart_grid, compute_geometry, init_res_sol, make_rock, vertical_well
from pymrst.torch_physics import (
    OilWaterPhysicsResiduals,
    generate_surrogate_sample,
    infer_saturation_bounds,
    project_physical_bounds,
)
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise


def main() -> None:
    with gravity_context("reset", "on"):
        G = compute_geometry(cart_grid([6, 4, 2], [60.0, 40.0, 20.0]))
        kx = (70.0 + 10.0 * np.sin(np.arange(G.cells.num, dtype=np.float64))) * milli * darcy
        rock = make_rock(G, np.column_stack([kx, 0.8 * kx, 0.25 * kx]), 0.22)
        fluid = init_simple_adi_fluid(
            phases="WO",
            mu=[1.0 * centi * poise, 2.5 * centi * poise],
            rho=[1000.0 * kilogram / (meter ** 3), 820.0 * kilogram / (meter ** 3)],
            n=[2.0, 2.0],
            c=[1e-5 / barsa, 2e-5 / barsa],
            p_ref=120.0 * barsa,
            c_r=1e-5 / barsa,
            s_min=[0.1, 0.15],
        )
        W = vertical_well(
            None, G, rock, 0, 0, [0, 1], well_type="rate", val=3.0 / day, comp_i=[1.0, 0.0], name="INJ1", sign=1
        )
        W = vertical_well(
            W, G, rock, 5, 3, [0, 1], well_type="bhp", val=110.0 * barsa, comp_i=[1.0, 0.0], name="PROD1", sign=-1
        )
        sched = simple_schedule(np.full(4, 15.0 * day, dtype=np.float64), W=W)
        state0 = init_res_sol(G, 120.0 * barsa, [0.15, 0.85])
        model = TwoPhaseOilWaterModel(G, rock, fluid, tol_cnv=1e-9, tol_mb=1e-11, tol_well=1e-11)

        sample = generate_surrogate_sample(state0, model, sched)
        phys = OilWaterPhysicsResiduals.from_model(model, wells=W)

        exact_metrics = phys.compute_loss(
            sample["p_grid"],
            sample["sw_grid"],
            p0=sample["p0_grid"],
            sw0=sample["sw0_grid"],
            dts=sample["dts"],
            qws_seq=sample["qws_seq"],
            qos_seq=sample["qos_seq"],
            bhp_seq=sample["bhp_seq"],
            well_cdp_seq=sample["well_cdp"],
        )
        print(
            f"Ground truth (grid shape {sample['p_grid'].shape}): "
            f"L_pde={exact_metrics['loss_pde']:.3e}, L_well={exact_metrics['loss_well']:.3e}, "
            f"max_cnv={exact_metrics['max_cnv']:.3e}"
        )

        # Simulate unconstrained neural proxy prediction with out-of-bounds saturation
        rng = np.random.RandomState(7)
        p_noisy = sample["p_seq"] + 1.5 * barsa * rng.randn(*sample["p_seq"].shape)
        sw_noisy = sample["sw_seq"] + 0.06 * rng.randn(*sample["sw_seq"].shape)
        qws_noisy = sample["qws_seq"] * (1.0 + 0.08 * rng.randn(*sample["qws_seq"].shape))
        qos_noisy = sample["qos_seq"] * (1.0 + 0.08 * rng.randn(*sample["qos_seq"].shape))
        bhp_noisy = sample["bhp_seq"] + 0.5 * barsa * rng.randn(*sample["bhp_seq"].shape)

        sw_min, sw_max = infer_saturation_bounds(fluid)
        p_cur, sw_cur = project_physical_bounds(
            p_noisy, sw_noisy, p_min=50.0 * barsa, sw_min=sw_min, sw_max=sw_max, mode="clip"
        )

        # Pack normalized state trajectory vector for L-BFGS-B physics projection refinement
        n_t, n_c = p_cur.shape
        n_w = qws_noisy.shape[1]
        q_scale = 1.0 / day
        n_p = n_t * n_c
        n_q = n_t * n_w

        def _pack(pa, sa, qwa, qoa, ba):
            return np.concatenate(
                [pa.ravel() / barsa, sa.ravel(), qwa.ravel() / q_scale, qoa.ravel() / q_scale, ba.ravel() / barsa]
            )

        def _unpack(x):
            i1, i2, i3, i4 = n_p, 2 * n_p, 2 * n_p + n_q, 2 * n_p + 2 * n_q
            return (
                x[:i1].reshape(n_t, n_c) * barsa,
                x[i1:i2].reshape(n_t, n_c),
                x[i2:i3].reshape(n_t, n_w) * q_scale,
                x[i3:i4].reshape(n_t, n_w) * q_scale,
                x[i4:].reshape(n_t, n_w) * barsa,
            )

        # Build converged-cdp WellSol wrappers matching sample["well_cdp"]
        from pymrst.core.state import WellSol

        cdp_arr = sample["well_cdp"]
        ws_seq = []
        for t in range(n_t):
            row = []
            off = 0
            for k, w in enumerate(W):
                nperf = int(w.cells.size)
                row.append(
                    WellSol(
                        flux=np.zeros(nperf, dtype=np.float64),
                        pressure=float(bhp_noisy[t, k]),
                        cdp=cdp_arr[t, off : off + nperf].copy(),
                        status=w.status,
                        name=w.name,
                        type=w.type,
                        val=w.val,
                        sign=w.sign,
                    )
                )
                off += nperf
            ws_seq.append(row)

        def _obj(x):
            pa, sa, qwa, qoa, ba = _unpack(x)
            m, g = phys.loss_and_grad(
                pa,
                sa,
                p0=sample["p0"],
                sw0=sample["sw0"],
                dts=sample["dts"],
                qws_seq=qwa,
                qos_seq=qoa,
                bhp_seq=ba,
                well_sols_seq=ws_seq,
                schedule=sched,
            )
            gx = np.concatenate(
                [
                    g["p_seq"].ravel() * barsa,
                    g["sw_seq"].ravel(),
                    g["qws_seq"].ravel() * q_scale,
                    g["qos_seq"].ravel() * q_scale,
                    g["bhp_seq"].ravel() * barsa,
                ]
            )
            return float(m["total"]), gx

        x0 = _pack(p_cur, sw_cur, qws_noisy, qos_noisy, bhp_noisy)
        m0 = phys.compute_loss(
            p_cur, sw_cur, p0=sample["p0"], sw0=sample["sw0"], dts=sample["dts"],
            qws_seq=qws_noisy, qos_seq=qos_noisy, bhp_seq=bhp_noisy, well_cdp_seq=cdp_arr,
        )
        print(
            f"Projected noisy proxy init: L_pde={m0['loss_pde']:.3e}, "
            f"L_well={m0['loss_well']:.3e}, total={m0['total']:.3e}"
        )

        bounds = (
            [(50.0, None)] * n_p
            + [(sw_min, sw_max)] * n_p
            + [(None, None)] * (2 * n_q)
            + [(50.0, None)] * n_q
        )
        res = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 25})
        p_opt, sw_opt, qw_opt, qo_opt, b_opt = _unpack(res.x)
        m_end = phys.compute_loss(
            p_opt, sw_opt, p0=sample["p0"], sw0=sample["sw0"], dts=sample["dts"],
            qws_seq=qw_opt, qos_seq=qo_opt, bhp_seq=b_opt, well_cdp_seq=cdp_arr,
        )
        drop = 100.0 * (m0["total"] - m_end["total"]) / max(m0["total"], 1e-30)
        print(
            f"After {res.nit} physics VJP L-BFGS-B steps: L_pde={m_end['loss_pde']:.3e}, "
            f"L_well={m_end['loss_well']:.3e}, total={m_end['total']:.3e} (-{drop:.2f}%)"
        )


if __name__ == "__main__":
    main()
