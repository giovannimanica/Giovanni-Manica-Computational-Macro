# Calibration to France and the SMIC experiment.

# ==========================================================================================
# Calibration
# ==========================================================================================

# Calibration to France, monthly.
#
# Externally set: β (4% a year), γ = 2, b = 0.57 (ARE rule), θ = 0.65, σz = 0.1, π = 1/24,
# g = average step of each industry grid. Normalization: SMIC = 1.
# Internally calibrated, with a root finder (all targets matched exactly):
#   α          from the employment -> unemployment flow (closed form)
#   λ, μx, σx  jointly, to the job-finding rate, the median wage and the share at the SMIC
#   μx of each industry, to the share of its employees paid at a floor
#   α_k        falling with the level: entry/top ratio = job loss at 15-24 / at 50-64

"Read data/targets.csv into a NamedTuple name => value."
function read_targets(path)
    rows = readdlm(path, ',', String; skipstart = 1)
    return NamedTuple(Symbol(r[1]) => parse(Float64, r[2]) for r in eachrow(rows))
end

"Read data/grids.csv: for each industry, its floors relative to the SMIC in force."
function read_grids(path)
    rows = readdlm(path, ','; skipstart = 1)
    grids = Dict{String, Vector{Float64}}()
    for r in eachrow(rows)
        push!(get!(grids, String(r[1]), Float64[]), r[5] / r[6])
    end
    return grids
end

"""
    monthly_from_quarterly(P_UE, P_EU; months = 3)

INSEE observes people three months apart. Treat employment status as a two-state chain in
continuous time with hazards f (U->E) and s (E->U): over three months
P_UE + P_EU = 1 - exp(-3(f+s)) and f/s = P_UE/P_EU. Returns monthly probabilities.
"""
function monthly_from_quarterly(P_UE, P_EU; months = 3)
    total = -log(1 - P_UE - P_EU) / months
    f = total * P_UE / (P_UE + P_EU)
    s = total * P_EU / (P_UE + P_EU)
    return (; p_UE = 1 - exp(-f), p_EU = 1 - exp(-s), f, s)
end

# The root finder: `calibrate`, from Fabio's calibration_solver.jl (included unchanged in
# run_all.jl). It maps parameters to moments and lets NLsolve find the parameters at which
# model moment = target for every target, with relative residuals; to_model/from_model
# keep each parameter in its admissible range.

"""
    calibrate_economy(T; θ0, kw...)

Aggregate economy: one level per job, the SMIC as the only floor. Finds λ, μx, σx so that
the job-finding rate, the median wage (relative to the SMIC) and the share of employees at
the SMIC equal their targets. θ0: the values found earlier by hand. Targets and transformations
as in section 5 of calibration_solver.jl.
"""
function calibrate_economy(T; θ0 = [0.171, 0.834, 0.3675], kw...)
    moments(θ) = (e = economy(θ[2], θ[3], θ[1]; kw...); [e.p, e.median_wage, e.share_at_smic])
    targets = [T.p_UE, 1 / T.smic_over_median, T.share_at_smic]
    to_model(z) = [logistic(z[1]), z[2], exp(z[3])]      # λ in (0, 1), σx > 0
    from_model(θ) = [logit(θ[1]), θ[2], log(θ[3])]
    θ, m, sol = calibrate(moments, targets, θ0; to_model, from_model)
    return (; λ = θ[1], μx = θ[2], σx = θ[3], moments = m, targets, converged = converged(sol))
end

"""
    separation_by_level(K, π, ᾱ, ratio)

α_k = α₁ δ^(k-1), with α₁/α_K = ratio and the mean over employed workers equal to ᾱ (so
the aggregate employment -> unemployment flow is unchanged). δ in closed form, α₁ by
bisection: the level shares depend on α_k, so the mean has no closed form.
"""
function separation_by_level(K, π, ᾱ, ratio)
    δ = (1 / ratio)^(1 / (K - 1))
    gap(a1) = ᾱ - mean_α((; αs = a1 .* δ .^ (0:(K - 1)), π, K))      # decreasing in α₁
    a1 = bisect_decreasing(gap, ᾱ / (10 * ratio), ᾱ * ratio)
    return a1 .* δ .^ (0:(K - 1))
end

"""
    calibrate_industry(target, σx, λ, μ0; kw...)

μx of an industry so that its share of employees paid at a floor equals the target. `kw`
carry the industry's ladder and floors. Same wrapper as the aggregate calibration.
"""
function calibrate_industry(target, σx, λ, μ0; kw...)
    moments(θ) = [economy(θ[1], σx, λ; median = false, kw...).share_at_floor]
    θ, m, sol = calibrate(moments, [target], [μ0])
    return (; μx = θ[1], share_at_floor = m[1], converged = converged(sol))
end

# ==========================================================================================
# Industries and the SMIC experiment
# ==========================================================================================

# The industry versions of the model and the SMIC experiment.

"Average step of a grid: the productivity growth per level assumed for that industry."
avg_step(grid) = (grid[end] / grid[1])^(1 / (length(grid) - 1)) - 1

"Keyword arguments of an industry: its grid as a ladder, promotions, separation by level."
function industry_setup(grid; α, π, ratio)
    K = length(grid)
    return (; α, K, π, g = avg_step(grid), floors = grid, αs = separation_by_level(K, π, α, ratio))
end

"""
    smic_experiment(μx, σx, λ, setup; increases)

Raise the SMIC by each value in `increases` (0.10 = +10%), in two ways: the industry keeps
its grid ("fixed"), or scales the whole grid by the same factor ("renegotiated").
"""
function smic_experiment(μx, σx, λ, setup; increases = 0.0:0.01:0.15)
    run(smic, floors) = economy(μx, σx, λ; median = false, setup..., smic, floors)
    fixed = [run(1 + d, setup.floors) for d in increases]
    renegotiated = [run(1 + d, setup.floors .* (1 + d)) for d in increases]
    return (; increases, fixed, renegotiated)
end
