# Accuracy checks: the QuantEcon lecture by value function iteration, the simulation of one
# worker against the steady-state formulas, and the continuity of the moments.

# ==========================================================================================
# The QuantEcon lecture
# ==========================================================================================

# Baseline: the QuantEcon lecture "Job Search II: Search and Separation"
# (https://python.quantecon.org/mccall_model_with_separation.html), same parameters.
# Used only as a check: value function iteration here, and the fixed point in h of
# calibration_solver.jl, must both give the lecture's reservation wage, 11.8644.

# Value function iteration on both value functions, v_e(w) and v_u(w). `m` holds the
# lecture's parameters, as built by mccall_params() in calibration_solver.jl.
function lecture_vfi(m; tol = 1e-10, max_iter = 100_000)
    (; α, β, γ, c, w, q) = m
    v_e, v_u = ones(length(w)), ones(length(w))
    for _ in 1:max_iter
        Ev_u = sum(v_u .* q)
        v_e_new = u.(w, γ) .+ β .* ((1 - α) .* v_e .+ α * Ev_u)
        v_u_new = max.(v_e, u(c, γ) + β * Ev_u)
        err = max(maximum(abs.(v_e_new .- v_e)), maximum(abs.(v_u_new .- v_u)))
        v_e, v_u = v_e_new, v_u_new
        err < tol && return v_e, v_u
    end
    error("lecture_vfi did not converge")
end

# Reservation wage as in the lecture: the first grid wage that is accepted
function lecture_wbar_vfi(m)
    v_e, v_u = lecture_vfi(m)
    return m.w[findfirst(v_e .>= v_u)]
end

# ==========================================================================================
# Simulation and continuity
# ==========================================================================================

# Accuracy checks: a simulated worker against the steady-state formulas.

"""
    simulate_type(m, s, T; rng)

Follow one worker of type m for T months: offers arrive with probability λ, log z is drawn
from its truncated distribution, the firm creates the job if log z is above the threshold,
the worker accepts with the probability of the offer's bin. Then wages, promotions and job
losses month by month. Returns the share of months unemployed, the share of employed
months paid at a floor, and the share of employed months on each level.
"""
function simulate_type(m, s, T; rng)
    draw = truncated(m.dist, m.log_edges[1], m.log_edges[end])
    G = (1 + m.g) .^ (0:(m.K - 1))
    F = max.(m.floors, m.smic)
    emp, k, logz = false, 0, 0.0
    unemployed, at_floor = 0, 0
    on_level = zeros(Int, m.K)
    for _ in 1:T
        if !emp && rand(rng) < m.λ                           # an offer arrives
            lz = rand(rng, draw)
            if lz >= s.t_create                              # the firm creates the job
                j = clamp(searchsortedlast(m.log_edges, lz), 1, length(m.z))
                if rand(rng) < s.accept[j]                   # the worker accepts
                    emp, k, logz = true, 1, lz
                end
            end
        end
        if emp
            on_level[k] += 1
            at_floor += m.θ * m.x * exp(logz) * G[k] < F[k]  # the floor raised the wage
            if rand(rng) < m.αs[k]                           # job ends at the end of the month
                emp = false
            elseif k < m.K && rand(rng) < m.π                # otherwise maybe a promotion
                k += 1
            end
        else
            unemployed += 1
        end
    end
    employed = T - unemployed
    return (; u = unemployed / T, at_floor = at_floor / employed, levels = on_level ./ employed)
end

"""
    simulation_check(m, s, T, seeds)

Simulate the type once per seed (T months each) and return, for each statistic, the mean
across seeds and its standard error, std / √(number of seeds).
"""
function simulation_check(m, s, T, seeds)
    runs = [simulate_type(m, s, T; rng = Xoshiro(seed)) for seed in seeds]
    stat(f) = (mean = mean(f.(runs)), se = std(f.(runs)) / sqrt(length(runs)))
    return (; u = stat(r -> r.u), at_floor = stat(r -> r.at_floor), level1 = stat(r -> r.levels[1]))
end

"""
    continuity_sweep(name, grid, cal, α)

Moments of the aggregate economy as one parameter (`:λ` or `:σx`) moves along `grid`, the
other two at their calibrated values, with the smooth and with the hard accept/reject rule.
"""
function continuity_sweep(name, grid, cal, α)
    run(v; kw...) = name == :λ ? economy(cal.μx, cal.σx, v; α, kw...) :
                    economy(cal.μx, v, cal.λ; α, kw...)
    smooth = [run(v) for v in grid]
    hard = [run(v; τ0 = 1e-10) for v in grid]
    return (; name, grid, smooth, hard)
end

"Largest change of a moment between neighbouring points of a sweep."
largest_jump(v) = maximum(abs.(diff(v)))
