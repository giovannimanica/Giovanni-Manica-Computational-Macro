# The model: tools (utility, smooth maximum, bisection), one worker type, and the steady
# state of the economy obtained by aggregating over types.

# ==========================================================================================
# Tools
# ==========================================================================================

# Small numerical tools used everywhere: CRRA utility, a smooth maximum, and bisection.

"CRRA utility; log utility when γ = 1."
u(x, γ) = γ == 1 ? log(x) : (x^(1 - γ) - 1) / (1 - γ)

# logistic and logit come from calibration_solver.jl (see main.jl)

"""
    smoothmax(a, b, τ)

Expected maximum of a and b when each option carries a small logistic taste shock of
scale τ (the log-sum-exp formula, centred). It tends to max(a, b) as τ → 0.
"""
smoothmax(a, b, τ) = max(a, b) + τ * log1p(exp(-abs(a - b) / τ))

"""
    bisect_decreasing(f, lo, hi; tol = 1e-12)

Root of a decreasing function f with f(lo) ≥ 0, by bisection (the bracketing root finder
of week 5). If f(hi) > 0, the bracket is first widened upwards. The tolerance is relative.
If f(lo) is zero up to rounding, the root is lo itself.
"""
function bisect_decreasing(f, lo, hi; tol = 1e-12, max_widen = 60)
    flo = f(lo)
    if flo <= 0                          # root at lo (up to rounding), e.g. no job is ever accepted
        abs(flo) <= 1e-10 * max(1.0, abs(lo)) && return lo
        error("bisect_decreasing: f(lo) < 0, the root is not above lo")
    end
    widen = 0
    while f(hi) > 0                      # widen the bracket until it contains the root
        hi += hi - lo
        widen += 1
        widen > max_widen && error("bisect_decreasing: could not bracket the root")
    end
    while hi - lo > tol * max(1.0, abs(lo))
        mid = (lo + hi) / 2
        f(mid) > 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

# ==========================================================================================
# One worker type
# ==========================================================================================

# One worker type x in the extended McCall model: offers, pay ladder, worker and firm values,
# and the fixed point in h. Every function takes the NamedTuple built by `create_type_model`.
#
# Timing within a month: an unemployed worker gets an offer with probability λ. The offer
# is a match with productivity y = x z (1+g)^(k-1) on level k; the firm creates the job only
# if its value over the career is non-negative, and the worker accepts or rejects it. An
# employed worker earns the wage of their level; at the end of the month the job ends with
# probability α_k, otherwise the worker is promoted with probability π.

"""
    create_type_model(x; λ, α, kw...)

One worker type x. The match component z is lognormal, log z ~ N(0, σz) truncated at
±3.5σz, discretized in `nz` bins equally spaced in logs; each bin has the exact
probability of the truncated distribution. Wage on level k: max(θ y, floor_k, smic).
Benefit: b θ x, a share b of the type's typical wage.

`τ0` is the scale of the taste shocks that smooth the accept/reject decision; it is
rescaled by (θx)^(1-γ) so that every type gets the same smoothing in its own utility
units (with CRRA, the type's values scale with x^(1-γ)). Default τ0 = 0.3: in these units
the value of a SMIC job relative to h changes by about 1.2-2 from one bin of types to the
next, and the logistic goes from 10% to 90% over 4.4τ ≈ 1.3. So the acceptance of a bin
of types moves gradually as the margin crosses it, the same role as spreading a bin's
mass over its cell in Fabio's calibration_solver.jl. τ0 → 0 gives the hard rule.
"""
function create_type_model(x; λ, α, αs = nothing, θ = 0.65, b = 0.57, σz = 0.1, nz = 51,
        β = 0.96^(1 / 12), γ = 2.0, smic = 1.0, K = 1, π = 0.0, g = 0.0,
        floors = zeros(K), τ0 = 0.3)
    log_edges = collect(range(-3.5σz, 3.5σz, length = nz + 1))   # bin edges of log z
    log_z = (log_edges[1:(end - 1)] .+ log_edges[2:end]) ./ 2      # bin midpoints of log z
    dist = Normal(0.0, σz)                                        # distribution of log z
    total = cdf(dist, log_edges[end]) - cdf(dist, log_edges[1])   # truncation
    mass = diff(cdf.(dist, log_edges)) ./ total                   # probability of each bin
    z = exp.(log_z)
    y = (x .* z) .* ((1 + g) .^ (0:(K - 1)))'                       # nz × K productivity
    w = max.(θ .* y, floors', smic)                               # nz × K wages
    αs = isnothing(αs) ? fill(α, K) : αs                          # separation by level
    τ = τ0 * (θ * x)^(1 - γ)
    return (; x, λ, αs, β, γ, c = b * θ * x, θ, K, π, g, floors, smic, σz, τ,
        dist, total, log_edges, log_z, z, mass, y, w)
end

# Probability that log z lies between a and b (truncated distribution)
function prob_between(m, a, b)
    a = clamp(a, m.log_edges[1], m.log_edges[end])
    b = clamp(b, m.log_edges[1], m.log_edges[end])
    b <= a && return 0.0
    return (cdf(m.dist, b) - cdf(m.dist, a)) / m.total
end

# Probability, bin by bin, that log z lies above t: the density is split exactly at t
function mass_above(m, t)
    lower = clamp.(t, m.log_edges[1:(end - 1)], m.log_edges[2:end])
    return (cdf.(m.dist, m.log_edges[2:end]) .- cdf.(m.dist, lower)) ./ m.total
end

"""
    log_threshold(m, d)

Log z at which a function d, increasing in z and known at the bin midpoints, crosses
zero, by linear interpolation between midpoints (extrapolated at the ends). Because the
threshold moves continuously with the parameters, so do the moments built on it.
"""
function log_threshold(m, d)
    n = length(d)
    j = findfirst(d .>= 0)
    j = isnothing(j) ? n : max(j, 2)                  # use the segment (j-1, j)
    slope = (d[j] - d[j - 1]) / (m.log_z[j] - m.log_z[j - 1])
    slope <= 0 && return d[j] >= 0 ? -Inf : Inf       # flat: all bins or none
    return m.log_z[j - 1] - d[j - 1] / slope
end

# Worker's value of being employed on each level, given h (backward induction over levels)
function worker_values(m, h)
    (; β, γ, c, K, π, w, αs) = m
    v = zeros(size(w))
    a = αs[K]
    v[:, K] = (u.(w[:, K], γ) .+ a * (h - u(c, γ))) ./ (1 - β * (1 - a))   # top level
    for k in (K - 1):-1:1
        a = αs[k]
        v[:, k] = (u.(w[:, k], γ) .+ β * (1 - a) * π .* v[:, k + 1] .+ a * (h - u(c, γ))) ./
                  (1 - β * (1 - a) * (1 - π))
    end
    return v
end

# Firm's value of a filled job on each level: discounted profits over the career, no firing
function firm_values(m)
    (; β, K, π, y, w, αs) = m
    J = zeros(size(w))
    a = αs[K]
    J[:, K] = (y[:, K] .- w[:, K]) ./ (1 - β * (1 - a))
    for k in (K - 1):-1:1
        a = αs[k]
        J[:, k] = (y[:, k] .- w[:, k] .+ β * (1 - a) * π .* J[:, k + 1]) ./ (1 - β * (1 - a) * (1 - π))
    end
    return J
end

"""
    solve_type(m)

Solve one worker type. Firms create a job when J₁ ≥ 0: the threshold in log z is
interpolated and each bin's mass is split exactly at it. The value of rejecting, h,
solves a scalar equation, by bisection. Accepting an offer is a probability: a logistic
in (v₁ − h)/τ, which tends to the hard rule v₁ ≥ h as τ → 0.
"""
function solve_type(m)
    J = firm_values(m)
    t_create = log_threshold(m, J[:, 1])          # firms create jobs with log z above this
    created = mass_above(m, t_create)              # probability of a created job, by bin
    q = m.λ .* created                             # probability of a created offer, by bin
    no_offer = 1 - sum(q)
    uc = u(m.c, m.γ)
    resid(h) = uc + m.β * (sum(q .* smoothmax.(worker_values(m, h)[:, 1], h, m.τ)) + no_offer * h) - h
    h = bisect_decreasing(resid, uc / (1 - m.β), u(maximum(m.w), m.γ) / (1 - m.β))
    v = worker_values(m, h)
    accept = logistic.((v[:, 1] .- h) ./ m.τ)     # probability of accepting, by bin
    hires = q .* accept                            # probability of being hired, by bin
    return (; h, v, J, t_create, created, q, accept, hires, p = sum(hires))
end

# Steady-state share of employed workers on each level (it does not depend on the match)
function level_shares(m)
    (; π, K, αs) = m
    s = zeros(K)
    s[1] = 1.0
    for k in 2:K
        outflow = k < K ? αs[k] + (1 - αs[k]) * π : αs[k]   # leaving level k
        s[k] = s[k - 1] * (1 - αs[k - 1]) * π / outflow          # promoted from k-1 / leaving k
    end
    return s ./ sum(s)
end

# Separation probability averaged over employed workers
mean_α(m) = sum(level_shares(m) .* m.αs)

# ==========================================================================================
# Moments: from one type to the economy
# ==========================================================================================

# From one type to the economy: steady-state statistics of each type, then averages over
# the distribution of types. All moments move continuously with the parameters, which the
# calibration solver needs: thresholds are interpolated, bin masses are split exactly with
# the lognormal distribution, and acceptance is a smooth probability.

"""
    type_grid(μx, σx; nx = 201, logx = (-1.5, 3.0))

Worker types x ~ LogNormal(μx, σx). The grid of types is FIXED (nx bins equally spaced in
log x on `logx`) and only the weights depend on μx and σx: each weight is the exact
lognormal mass of its bin, so the weights, and every moment, move continuously with μx
and σx. (With a grid that moves with μx and σx, a type crosses the point where it stops
accepting SMIC jobs and the moments jump.)
"""
function type_grid(μx, σx; nx = 201, logx = (-1.5, 3.0))
    edges = range(logx[1], logx[2], length = nx + 1)
    x = exp.((edges[1:(end - 1)] .+ edges[2:end]) ./ 2)
    ω = diff(cdf.(Normal(μx, σx), edges))
    outside = 1 - sum(ω)
    outside > 1e-4 && @warn "type grid misses $(round(100outside, digits = 3))% of the types: widen logx"
    return x, ω ./ sum(ω)
end

# Share of the hired mass of a bin, between log z = lo and hi, with log z below t
function share_below(m, lo, hi, t)
    den = prob_between(m, lo, hi)
    den <= 0 && return 0.0
    return prob_between(m, lo, min(hi, t)) / den
end

"""
    type_stats(m, s)

Steady state of one type: unemployment rate, job-finding rate, and, among its employed,
the distribution over (bin, level) `W`, the share paid at a floor (industry floor or SMIC),
the share paid exactly the SMIC, the mean wage and the mean gain per promotion.

Unemployment: u = ᾱ(1-p) / (ᾱ(1-p) + p), with ᾱ the separation rate averaged over levels.
Employed by (bin, level) = hires by bin × level shares: promotions and job losses do not
depend on the match, so the two factors are independent.
"""
function type_stats(m, s)
    created = sum(s.created)
    G = (1 + m.g) .^ (0:(m.K - 1))
    F = max.(m.floors, m.smic)                        # binding floor on each level
    lo = max.(s.t_create, m.log_edges[1:(end - 1)])     # hired part of each bin: [lo, hi]
    hi = m.log_edges[2:end]
    if s.p <= 0                                      # no job is ever created and accepted
        return (; u = 1.0, p = 0.0, created, at_floor = 0.0, at_smic = 0.0, mean_wage = 0.0,
            step_gain = 0.0, W = zeros(size(m.w)), lo, hi, G, F)
    end
    eu = mean_α(m) * (1 - s.p)
    u_x = eu / (eu + s.p)
    W = (s.hires ./ s.p) .* level_shares(m)'          # employed by (bin, level), sums to one
    t_floor = log.(F ./ (m.θ * m.x .* G))             # below this log z, the wage is the floor
    t_smic = [m.smic >= m.floors[k] ? t_floor[k] : -Inf for k in 1:m.K]
    nz = length(m.z)
    at_floor = sum(W[j, k] * share_below(m, lo[j], hi[j], t_floor[k]) for j in 1:nz, k in 1:m.K)
    at_smic = sum(W[j, k] * share_below(m, lo[j], hi[j], t_smic[k]) for j in 1:nz, k in 1:m.K)
    mean_wage = sum(W .* m.w)                         # bin midpoints; not a calibration target
    step_gain = m.K > 1 ?
                sum((s.hires ./ s.p) .* sum(m.w[:, 2:end] ./ m.w[:, 1:(end - 1)] .- 1, dims = 2)) /
                (m.K - 1) :
                0.0
    return (; u = u_x, p = s.p, created, at_floor, at_smic, mean_wage, step_gain, W, lo, hi, G, F)
end

# Share of a type's employed with a wage at most w (exact within each bin)
function wage_cdf(m, t, w)
    total = 0.0
    for k in 1:m.K
        w < t.F[k] && continue                       # every wage on level k is at least its floor
        tk = log(w / (m.θ * m.x * t.G[k]))
        for j in eachindex(m.z)
            t.W[j, k] > 0 && (total += t.W[j, k] * share_below(m, t.lo[j], t.hi[j], tk))
        end
    end
    return total
end

"""
    economy(μx, σx, λ; median = true, nx = 201, kw...)

Solve every type and average over the type distribution. `kw` go to `create_type_model`
(α, θ, the ladder, the floors, the SMIC). Returns the unemployment rate, the job-finding
rate of the unemployed (what INSEE measures), the share of matches that firms create, and
among the employed: the median and mean wage, the shares paid at a floor and at the SMIC,
and the mean gain per promotion.
"""
function economy(μx, σx, λ; median = true, nx = 201, kw...)
    xs, ω = type_grid(μx, σx; nx)
    types = map(xs) do x                              # types are independent: solve each one
        m = create_type_model(x; λ, kw...)
        s = solve_type(m)
        (m, type_stats(m, s))
    end
    U = sum(ω[i] * types[i][2].u for i in eachindex(ω))
    outflow = sum(ω[i] * types[i][2].u * types[i][2].p for i in eachindex(ω))
    emp = [ω[i] * (1 - types[i][2].u) for i in eachindex(ω)]          # employed of each type
    E = sum(emp)
    avg(f) = sum(emp[i] * f(types[i][2]) for i in eachindex(ω)) / E
    median_wage = NaN
    if median
        cdf_w(w) = sum(emp[i] * wage_cdf(types[i]..., w) for i in eachindex(ω) if emp[i] > 0) / E
        lowest = minimum(minimum(t.F) for (_, t) in types)
        highest = maximum(maximum(m.w) for (m, _) in types)
        median_wage = cdf_w(lowest) >= 0.5 ? lowest :
                      bisect_decreasing(w -> 0.5 - cdf_w(w), lowest, highest; tol = 1e-10)
    end
    return (; u = U, p = outflow / U, created = sum(ω[i] * types[i][2].created for i in eachindex(ω)),
        median_wage, mean_wage = avg(t -> t.mean_wage), share_at_floor = avg(t -> t.at_floor),
        share_at_smic = avg(t -> t.at_smic), step_gain = avg(t -> t.step_gain))
end
