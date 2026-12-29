#!/usr/bin/env julia
# -*- coding: utf-8 -*-
# JutulDarcy.jl 3D Black-Oil Forward & Adjoint Sensitivity Runner for sim_optimizer.
#
# Usage:
#   julia --project=$HOME/.julia_sim_env jutul_runner.jl \
#       --data /mnt/d/.../SECTOR.DATA \
#       --out-json /mnt/d/.../jutul_result.json \
#       --mode adjoint \
#       --water-weight 0.25

using Jutul
using JutulDarcy
using GeoEnergyIO
using JSON3
using Statistics

const M3S_TO_STBD = 86400.0 / 0.158987294928
const PA_TO_PSIA = 1.0 / 6894.757293168

function parse_args(args)
    opts = Dict{String, String}(
        "mode" => "adjoint",
        "water-weight" => "0.25",
        "max-steps" => "0",
    )
    i = 1
    while i <= length(args)
        k = args[i]
        if startswith(k, "--") && i < length(args)
            opts[k[3:end]] = args[i+1]
            i += 2
        else
            i += 1
        end
    end
    return opts
end

function extract_well_summary(ws, dt_vec)
    # ws is a JutulDarcy.WellResults (from full_simulation_output / simulate_reservoir)
    n_t = length(dt_vec)
    days = cumsum(dt_vec) ./ 86400.0
    wells_dict = Dict{String, Any}()
    sec_oil = zeros(Float64, n_t)
    sec_wat = zeros(Float64, n_t)
    sec_inj = zeros(Float64, n_t)

    wnames = collect(keys(ws.wells))
    per_well = Vector{Dict{String, Any}}()

    for wsym in wnames
        wstr = String(wsym)
        # Skip outer boundary pseudo-wells in core totals
        is_bnd = startswith(wstr, "B_") || startswith(wstr, "BND_") || endswith(wstr, "_I") || endswith(wstr, "_P")
        wres = ws.wells[wsym]

        # JutulDarcy convention: producer rates are negative (outflow), injector rates positive
        q_o = haskey(wres, :orat) ? collect(Float64, wres[:orat]) : zeros(Float64, n_t)
        q_w = haskey(wres, :wrat) ? collect(Float64, wres[:wrat]) : zeros(Float64, n_t)
        bhp = haskey(wres, :bhp)  ? collect(Float64, wres[:bhp])  : fill(NaN, n_t)

        # Ensure matching length
        m = min(n_t, length(q_o), length(q_w))
        oil_stbd = [max(0.0, -q_o[t] * M3S_TO_STBD) for t in 1:m]
        wat_bwpd = [max(0.0, -q_w[t] * M3S_TO_STBD) for t in 1:m]
        inj_bwpd = [max(0.0,  q_w[t] * M3S_TO_STBD) for t in 1:m]
        bhp_psia = [isfinite(bhp[t]) ? bhp[t] * PA_TO_PSIA : NaN for t in 1:m]

        mean_o = m > 0 ? mean(oil_stbd) : 0.0
        mean_w = m > 0 ? mean(wat_bwpd) : 0.0
        mean_i = m > 0 ? mean(inj_bwpd) : 0.0
        role = (mean_i > max(mean_o, mean_w)) ? "INJ" : "PRD"
        wct = (mean_o + mean_w > 1.0) ? (100.0 * mean_w / (mean_o + mean_w)) : 0.0
        fin_b = filter(x -> isfinite(x) && x > 50.0, bhp_psia)
        mean_bhp = isempty(fin_b) ? nothing : round(mean(fin_b), digits=1)

        if !is_bnd
            for t in 1:m
                sec_oil[t] += oil_stbd[t]
                sec_wat[t] += wat_bwpd[t]
                sec_inj[t] += inj_bwpd[t]
            end
            push!(per_well, Dict{String, Any}(
                "well" => wstr,
                "role" => role,
                "oil_bopd" => round(mean_o, digits=2),
                "water_bwpd" => round(mean_w, digits=2),
                "inj_bwpd" => round(mean_i, digits=2),
                "wct_pct" => round(wct, digits=2),
                "bhp_psia" => mean_bhp,
            ))
        end
    end

    sort!(per_well, by = x -> (x["role"], -x["oil_bopd"], -x["inj_bwpd"]))
    sec_wct = [
        (sec_oil[t] + sec_wat[t] > 1.0) ? round(100.0 * sec_wat[t] / (sec_oil[t] + sec_wat[t]), digits=2) : 0.0
        for t in 1:n_t
    ]
    curves = Dict{String, Any}(
        "days" => [round(d, digits=1) for d in days],
        "sector_oil_bopd" => [round(x, digits=2) for x in sec_oil],
        "sector_water_bwpd" => [round(x, digits=2) for x in sec_wat],
        "sector_wct_pct" => sec_wct,
        "sector_inj_bwpd" => [round(x, digits=2) for x in sec_inj],
    )
    totals = Dict{String, Any}(
        "oil_mean_bopd" => round(mean(sec_oil), digits=2),
        "water_mean_bwpd" => round(mean(sec_wat), digits=2),
        "inj_mean_bwpd" => round(mean(sec_inj), digits=2),
        "wct_mean_pct" => round(mean(sec_wct), digits=2),
        "wct_end_pct" => isempty(sec_wct) ? 0.0 : sec_wct[end],
    )
    return curves, totals, per_well
end

function run_adjoint_sensitivities(case, result, water_weight::Float64, producer_names::Set{String})
    # Objective: maximize cumulative oil - water_weight * cumulative water over core producers ONLY
    model = case.model
    wnames = [k for k in keys(model.models) if k != :Reservoir && k != :Facility]
    core_prds = Symbol[]
    for w in wnames
        ws = String(w)
        if ws in producer_names
            push!(core_prds, w)
        end
    end

    G_obj = (model_step, state_step, dt_step, step_info, forces_step) -> begin
        val = 0.0
        for w in core_prds
            qo = JutulDarcy.compute_well_qoi(model_step, state_step, forces_step, w, :orat)
            qw = JutulDarcy.compute_well_qoi(model_step, state_step, forces_step, w, :wrat)
            # Producer rates are negative -> -qo is oil production rate (m3/s -> bbl over dt_step)
            val += dt_step * ((-qo) - water_weight * (-qw)) * (M3S_TO_STBD / 86400.0)
        end
        return val
    end

    sens = solve_adjoint_sensitivities(case, result, G_obj)
    ranked = Vector{Dict{String, Any}}()

    for w in wnames
        ws = String(w)
        if startswith(ws, "B_") || startswith(ws, "BND_") || endswith(ws, "_I") || endswith(ws, "_P")
            continue
        end
        wi_grad = 0.0
        if haskey(sens, w)
            wsens = sens[w]
            if haskey(wsens, :WellIndices)
                wi_grad = Float64(sum(wsens[:WellIndices]))
            elseif haskey(wsens, :well_index)
                wi_grad = Float64(sum(wsens[:well_index]))
            elseif haskey(wsens, :WI)
                wi_grad = Float64(sum(wsens[:WI]))
            end
        end
        # Scale dimensionless elasticity (dJ/dWI * WI_sum = bbl per 100% WI increase) for fair cross-well ranking
        wi_val = 1.0
        if haskey(case.parameters, w)
            p_w = case.parameters[w]
            if haskey(p_w, :WellIndices)
                wi_val = max(1e-18, Float64(sum(p_w[:WellIndices])))
            elseif haskey(p_w, :well_index)
                wi_val = max(1e-18, Float64(sum(p_w[:well_index])))
            end
        end
        elasticity = wi_grad * wi_val
        is_prd = ws in producer_names
        direction = if is_prd
            elasticity > 10.0 ? "提产/酸化/补孔增油灵敏" : (elasticity < -10.0 ? "控水/堵水降含水灵敏" : "中性")
        else
            elasticity > 10.0 ? "加大注水驱油正效应" : (elasticity < -10.0 ? "控注/调剖防窜水效应" : "中性")
        end
        push!(ranked, Dict{String, Any}(
            "well" => ws,
            "role" => is_prd ? "PRD" : "INJ",
            "dJ_dWI_sum" => wi_grad,
            "wi_elasticity_bbl" => round(elasticity, digits=2),
            "abs_elasticity" => round(abs(elasticity), digits=2),
            "recommendation" => direction,
        ))
    end
    sort!(ranked, by = x -> -x["abs_elasticity"])

    # Reservoir transmissibility / permeability gradient summary
    perm_stats = Dict{String, Any}()
    if haskey(sens, :Reservoir)
        rs = sens[:Reservoir]
        gk = haskey(rs, :Transmissibilities) ? :Transmissibilities : (haskey(rs, :permeability) ? :permeability : nothing)
        if gk !== nothing
            pg = vec(Float64.(rs[gk]))
            perm_stats = Dict{String, Any}(
                "key" => String(gk),
                "n_entries" => length(pg),
                "l2_norm" => round(sqrt(sum(abs2, pg)), sigdigits=5),
                "max_abs" => round(maximum(abs.(pg)), sigdigits=5),
            )
        end
    end

    return Dict{String, Any}(
        "water_weight" => water_weight,
        "ranked_wells" => ranked,
        "reservoir_trans_grad" => perm_stats,
    )
end

function main()
    t_all = time()
    opts = parse_args(ARGS)
    data_path = get(opts, "data", "")
    out_json = get(opts, "out-json", "")
    mode = lowercase(get(opts, "mode", "adjoint"))
    water_weight = parse(Float64, get(opts, "water-weight", "0.25"))
    max_steps = parse(Int, get(opts, "max-steps", "0"))

    if isempty(data_path) || !isfile(data_path)
        error("Missing or invalid --data path: $(data_path)")
    end

    out = Dict{String, Any}(
        "status" => "FAILED",
        "data_path" => data_path,
        "mode" => mode,
        "jutul_version" => string(pkgversion(JutulDarcy)),
    )

    try
        t0 = time()
        case = setup_case_from_data_file(data_path)
        if max_steps > 0 && length(case.dt) > max_steps
            case = case[1:max_steps]
        end
        setup_sec = round(time() - t0, digits=2)

        t1 = time()
        sim_res = simulate_reservoir(case; info_level=-1, max_timestep_cuts=15)
        sim_sec = round(time() - t1, digits=2)

        curves, totals, per_well = extract_well_summary(sim_res.wells, case.dt)
        mesh = reservoir_domain(case.model).representation
        n_cells = number_of_cells(mesh)

        adj_out = nothing
        adj_sec = 0.0
        adj_err = nothing
        if mode == "adjoint"
            t2 = time()
            try
                prd_set = Set{String}([pw["well"] for pw in per_well if pw["role"] == "PRD"])
                adj_out = run_adjoint_sensitivities(case, sim_res.result, water_weight, prd_set)
                adj_sec = round(time() - t2, digits=2)
            catch e_adj
                adj_sec = round(time() - t2, digits=2)
                adj_err = sprint(showerror, e_adj)
            end
        end

        out["status"] = "DONE"
        out["setup_sec"] = setup_sec
        out["sim_sec"] = sim_sec
        out["adjoint_sec"] = adj_sec
        out["elapsed_sec"] = round(time() - t_all, digits=2)
        out["n_cells"] = n_cells
        out["n_steps"] = length(case.dt)
        out["sector_totals"] = totals
        out["curves"] = curves
        out["per_well"] = per_well
        out["adjoint"] = adj_out
        out["adjoint_error"] = adj_err
    catch exc
        out["status"] = "FAILED"
        bt = catch_backtrace()
        out["error"] = sprint(showerror, exc, bt)
        out["elapsed_sec"] = round(time() - t_all, digits=2)
    end

    txt = JSON3.write(out)
    if !isempty(out_json)
        mkpath(dirname(abspath(out_json)))
        open(out_json, "w") do io
            write(io, txt)
        end
    end
    println(txt)
end

main()
