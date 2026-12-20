# Launch file: reproduces every number, table and figure of the project from scratch.
# Run from the repository root:   julia --project=. run_all.jl
# Everything it produces goes to output/; every random seed is set here.

using Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()

using DelimitedFiles, Distributions, NLsolve, Plots, Printf, Random, Statistics

# Fabio's calibration_solver.jl, unchanged. It goes in its own module so that the names of
# its example (p0, targets, θ, ...) stay separate from the ones used here. Including it
# also runs that example; its results are reported in step 1.
module FabioSolver
include("src/calibration_solver.jl")
end
import .FabioSolver: calibrate, logistic, logit

include("src/model.jl")          # tools, one worker type, aggregation over types
include("src/calibration.jl")    # calibration to France, industries, SMIC experiment
include("src/checks.jl")         # lecture check, simulation, continuity
include("src/figures.jl")        # figures, tables, numbers.tex

const SEEDS = 1:20                # the simulation check runs once per seed
const T_SIM = 1_000_000           # months simulated per seed
const OUT = joinpath(@__DIR__, "output")
mkpath(joinpath(OUT, "figures"))
mkpath(joinpath(OUT, "tables"))
const LOG = open(joinpath(OUT, "checks.txt"), "w")
note(args...) = (println(args...); println(LOG, args...); flush(LOG))
t_start = time()

# ------------------------------------------------------------------------------------------
note("1. Baseline: the QuantEcon lecture, and the example in calibration_solver.jl")
lecture = FabioSolver.mccall_params()
w_bar_vfi = lecture_wbar_vfi(lecture)
w_bar_h = FabioSolver.solve_mccall(lecture).w_bar_grid
note("   reservation wage, value function iteration: ", f4(w_bar_vfi), "   fixed point in h: ", f4(w_bar_h),
    "   (lecture: 11.8644)")
note("   example: c = ", f4(FabioSolver.θ[1]), ", α = ", f4(FabioSolver.θ[2]), ", moments ",
    join(f4.(FabioSolver.m), ", "), " (targets ", join(f4.(FabioSolver.targets), ", "), ")")

# ------------------------------------------------------------------------------------------
note("\n2. Targets and the separation rate")
T0 = read_targets(joinpath(@__DIR__, "data", "targets.csv"))
flows = monthly_from_quarterly(T0.quarterly_UE, T0.quarterly_EU)
naive_EU = 1 - (1 - T0.quarterly_EU)^(1 / 3)
α_cal = flows.p_EU / (1 - flows.p_UE)                 # model: E->U flow = α (1 - p)
T = merge(T0, (; p_UE = flows.p_UE, p_EU = flows.p_EU))
note("   monthly U->E ", f4(flows.p_UE), ", E->U ", @sprintf("%.5f", flows.p_EU),
    " (naive conversion: ", @sprintf("%.5f", naive_EU), "), α = ", @sprintf("%.5f", α_cal))

# ------------------------------------------------------------------------------------------
note("\n3. Aggregate calibration: λ, μx, σx with the root finder")
t = time()
cal = calibrate_economy(T; α = α_cal)
agg = economy(cal.μx, cal.σx, cal.λ; α = α_cal)
note("   converged: ", cal.converged, " in ", @sprintf("%.1f", time() - t), " s")
note("   λ = ", f4(cal.λ), ", μx = ", f4(cal.μx), ", σx = ", f4(cal.σx))
note("   job finding ", f4(agg.p), " (target ", f4(T.p_UE), "), median wage ", f4(agg.median_wage),
    " (target ", f4(1 / T.smic_over_median), "), at SMIC ", f4(agg.share_at_smic), " (target ", f4(T.share_at_smic), ")")
note("   not targeted: unemployment ", f4(agg.u), " (INSEE ", f4(T.unemployment_rate), ")")

# ------------------------------------------------------------------------------------------
note("\n4. Continuity of the moments: vary one parameter, keep the other two at their calibrated values")
# Fixed type grid: the moments move continuously in μx and σx even with the hard rule.
# λ changes which types accept SMIC jobs: with the hard rule a whole bin of types flips at once.
sweeps = [continuity_sweep(:λ, range(cal.λ - 0.02, cal.λ + 0.02, length = 41), cal, α_cal),
    continuity_sweep(:σx, range(cal.σx - 0.03, cal.σx + 0.03, length = 31), cal, α_cal)]
for sw in sweeps
    note("   ", sw.name, ": largest change between neighbouring points, share at SMIC: smooth ",
        f4(largest_jump([e.share_at_smic for e in sw.smooth])), ", hard rule ",
        f4(largest_jump([e.share_at_smic for e in sw.hard])), "; job finding: smooth ",
        f4(largest_jump([e.p for e in sw.smooth])), ", hard rule ", f4(largest_jump([e.p for e in sw.hard])))
end
continuity_figure(sweeps, cal, joinpath(OUT, "figures", "continuity_check"))
sw_λ = sweeps[1]                                    # the sweep over λ, reported in the write-up

note("\n5. Sensitivity to the smoothing: recalibrate with τ0 = 0.15")
cal_half = calibrate_economy(T; θ0 = [cal.λ, cal.μx, cal.σx], α = α_cal, τ0 = 0.15)
note("   converged: ", cal_half.converged, "; λ ", f4(cal_half.λ),
    ", μx ", f4(cal_half.μx), ", σx ", f4(cal_half.σx), "  (τ0 = 0.3: ",
    f4(cal.λ), ", ", f4(cal.μx), ", ", f4(cal.σx), ")")

# ------------------------------------------------------------------------------------------
note("\n6. Industries: their own grids, ladder and separation by level; μx to the share at a floor")
grids = read_grids(joinpath(@__DIR__, "data", "grids.csv"))
π_cal = 1 / 24
ratio = T.EU_quarterly_15_24 / T.EU_quarterly_50_64
industries = [("food_retail", "Food retail", T.share_at_floor_food_retail, 0.57),
    ("metallurgy", "Metallurgy", T.share_at_floor_metallurgy, 1.03)]
ind = Dict{String, Any}()
for (key, label, target, μ0) in industries
    setup = industry_setup(grids[key]; α = α_cal, π = π_cal, ratio)
    c = calibrate_industry(target, cal.σx, cal.λ, μ0; setup...)
    e = economy(c.μx, cal.σx, cal.λ; setup...)
    ind[key] = (; label, setup, c, e)
    note("   ", rpad(label, 12), " K = ", setup.K, ", g = ",
        pc(setup.g, 2), "%, α_1 = ", @sprintf("%.5f", setup.αs[1]),
        ", α_K = ", @sprintf("%.5f", setup.αs[end]), ", μx = ", f4(c.μx), " (converged: ", c.converged, ")")
    note("   ", " "^12, " at a floor ", f4(e.share_at_floor),
        " (target ", f4(target), "), unemployment ", f4(e.u),
        ", median wage ", f3(e.median_wage), ", matches created ", f3(e.created))
end

# ------------------------------------------------------------------------------------------
note(
    "\n7. Simulation check: one worker, ", length(SEEDS), " seeds × ", T_SIM, " months, against the formulas",
    " (simulated: mean ± standard error across seeds)")
sim_rows = []
for key in ("food_retail", "metallurgy")
    r = ind[key]
    for q in (0.25, 0.5, 0.75)                      # types at the quartiles of the industry's distribution
        x = exp(r.c.μx + cal.σx * quantile(Normal(), q))
        m = create_type_model(x; λ = cal.λ, r.setup...)
        s = solve_type(m)
        st = type_stats(m, s)
        sim = simulation_check(m, s, T_SIM, SEEDS)
        pm(z) = f4(z.mean) * " ± " * f4(z.se)
        note("   ", rpad(r.label, 12), " x = ", f3(x), ": unemployment ", f4(st.u), " vs ", pm(sim.u),
            ", at a floor ", f4(st.at_floor), " vs ", pm(sim.at_floor),
            ", level 1 ", f4(level_shares(m)[1]), " vs ", pm(sim.level1))
        push!(sim_rows, (; label = r.label, q, x, u = st.u, at_floor = st.at_floor,
            level1 = level_shares(m)[1], sim))
    end
end
simulation_table(joinpath(OUT, "tables", "simulation_check.tex"), sim_rows)
# largest gap between formula and simulation, in standard errors (statistics with s.e. > 0)
gaps = [abs(f - z.mean) / z.se for r in sim_rows
        for (f, z) in ((r.u, r.sim.u), (r.at_floor, r.sim.at_floor), (r.level1, r.sim.level1)) if z.se > 0]
note("   largest gap between formula and simulation: ", @sprintf("%.1f", maximum(gaps)), " standard errors")

# ------------------------------------------------------------------------------------------
note("\n8. SMIC increases with a fixed or renegotiated grid")
exp_res = Dict(key => smic_experiment(ind[key].c.μx, cal.σx, cal.λ, ind[key].setup) for key in keys(ind))
for key in ("food_retail", "metallurgy")
    r = exp_res[key]
    experiment_table(r, joinpath(OUT, "tables", "experiment_$key.csv"))
    i10 = findfirst(≈(0.10), r.increases)
    note("   ", rpad(ind[key].label, 12), " SMIC +10%: unemployment ",
        pc(r.fixed[1].u), "% -> ", pc(r.fixed[i10].u),
        "% (fixed), ", pc(r.renegotiated[i10].u), "% (renegotiated); gain per promotion ", pc(r.fixed[1].step_gain, 2),
        "% -> ", pc(r.fixed[i10].step_gain, 2), "% (fixed)")
end
experiment_figure(exp_res, ind, ("food_retail", "metallurgy"), joinpath(OUT, "figures", "smic_experiment"))

# ------------------------------------------------------------------------------------------
# Numbers for the write-up, as LaTeX macros: \input{output/numbers.tex}, nothing retyped
numbers = ["wbarLecture" => f4(w_bar_h),
    "jumpSmicHard" => f4(largest_jump([e.share_at_smic for e in sw_λ.hard])),
    "jumpSmicSmooth" => f4(largest_jump([e.share_at_smic for e in sw_λ.smooth])),
    "jumpPHard" => f4(largest_jump([e.p for e in sw_λ.hard])),
    "jumpPSmooth" => f4(largest_jump([e.p for e in sw_λ.smooth])),
    "nSeeds" => string(length(SEEDS)), "simMaxGap" => @sprintf("%.1f", maximum(gaps)),
    "pUE" => pc(flows.p_UE, 2), "pEU" => pc(flows.p_EU, 3), "pEUnaive" => pc(naive_EU, 3),
    "alphaCal" => @sprintf("%.5f", α_cal),
    "lambdaCal" => f3(cal.λ), "muxCal" => f3(cal.μx), "sigmaxCal" => f3(cal.σx),
    "medianModel" => f3(agg.median_wage), "smicShareModel" => pc(agg.share_at_smic),
    "uModel" => pc(agg.u), "uData" => pc(T.unemployment_rate),
    "lambdaHalf" => f3(cal_half.λ), "muxHalf" => f3(cal_half.μx), "sigmaxHalf" => f3(cal_half.σx)]
for (key, tag) in (("food_retail", "Food"), ("metallurgy", "Metal"))
    r, x = ind[key], exp_res[key]
    i10 = findfirst(≈(0.10), x.increases)
    append!(numbers,
        ["mux$tag" => f3(r.c.μx), "u$tag" => pc(r.e.u), "floor$tag" => pc(r.e.share_at_floor),
            "K$tag" => string(r.setup.K), "g$tag" => pc(r.setup.g, 2),
            "uFixedTen$tag" => pc(x.fixed[i10].u), "uRenegTen$tag" => pc(x.renegotiated[i10].u),
            "gainZero$tag" => pc(x.fixed[1].step_gain, 2), "gainFixedTen$tag" => pc(x.fixed[i10].step_gain, 2),
            "createdZero$tag" => pc(x.fixed[1].created), "createdRenegTen$tag" => pc(x.renegotiated[i10].created)])
end
numbers_file(joinpath(OUT, "numbers.tex"), numbers)
calibration_table(joinpath(OUT, "tables", "calibration.tex"); α_cal, flows, T, cal, agg)

note("\nTotal running time: ", @sprintf("%.0f", time() - t_start), " s")
close(LOG)
