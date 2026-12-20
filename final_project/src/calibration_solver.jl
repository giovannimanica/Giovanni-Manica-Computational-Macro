# Calibration with a numerical solver
#
# Idea: instead of adjusting parameters by hand, write a function that maps the
# parameters to the model moments and let a root finder search for the
# parameters at which  model moment = target  holds for every target.
# With as many free parameters as targets, the targets are matched exactly.
#
# The example below uses the McCall model with separation from the QuantEcon
# lecture "Job Search II: Search and Separation", solved as a scalar fixed point
# in h (the value of rejecting an offer). With the lecture's default parameters
# it reproduces the reservation wage of 11.8644.
#
# Packages: ] add NLsolve Distributions

using NLsolve, Distributions

# 1. Model: McCall with separation (QuantEcon defaults)

u(x, γ) = γ == 1 ? log(x) : (x^(1 - γ) - 1) / (1 - γ)

function mccall_params(; α = 0.2, β = 0.98, γ = 2.0, c = 6.0,
                         n = 60, wmin = 10.0, wmax = 20.0)
    w = collect(range(wmin, wmax, length = n))
    q = pdf.(BetaBinomial(n - 1, 600, 400), 0:n-1)
    return (; α, β, γ, c, w, q)
end

# Value of employment at wage w, given h (closed form)
v_e(h, p) = (u.(p.w, p.γ) .+ p.α * (h - u(p.c, p.γ))) ./ (1 - p.β * (1 - p.α))

# Fixed point in h by bisection. The residual is strictly decreasing in h and
# the two endpoints below always bracket the root.
function solve_h(p; iters = 100)
    uc, uw = u(p.c, p.γ), u(p.w[end], p.γ)
    R(h) = uc + p.β * sum(max.(v_e(h, p), h) .* p.q) - h
    lo = uc / (1 - p.β)
    hi = (uw - p.α * uc) / ((1 - p.α) * (1 - p.β))
    for _ in 1:iters
        m = (lo + hi) / 2
        R(m) > 0 ? (lo = m) : (hi = m)
    end
    return (lo + hi) / 2
end

function solve_mccall(p)
    h = solve_h(p)
    d = v_e(h, p) .- h
    i = findfirst(d .>= 0)
    i === nothing && return (; h, w_bar_grid = Inf, w_bar = Inf)
    w_bar_grid = p.w[i]      # as in the lecture: first grid wage that is accepted
    # Reservation wage between grid points, by linear interpolation of v_e(w) - h
    w_bar = i == 1 ? p.w[1] :
            p.w[i-1] - d[i-1] / (d[i] - d[i-1]) * (p.w[i] - p.w[i-1])
    return (; h, w_bar_grid, w_bar)
end

# 2. Moments
#
# A root finder needs moments that move continuously with the parameters.
# On a discrete wage grid the acceptance probability jumps whenever the
# reservation wage crosses a grid point, and the solver gets stuck. Hence,
# each grid point's probability mass is spread evenly over its grid cell, so
# that the job finding rate changes smoothly with the reservation wage.
# The same issue applies to any moment computed on a grid (for example a share
# of workers at a wage floor): check that it changes continuously before
# handing it to the solver.

function mccall_moments(p)
    s = solve_mccall(p)
    Δ = p.w[2] - p.w[1]
    accept = clamp.((p.w .+ Δ / 2 .- s.w_bar) ./ Δ, 0, 1)
    f = sum(p.q .* accept)            # job finding rate (an offer every period)
    urate = p.α / (p.α + f)           # steady state unemployment rate
    return [f, urate]
end

# 3. Generic calibration wrapper
#
# moments(θ)  : parameter vector -> vector of model moments
# targets     : vector of data moments, same length as θ
# θ0          : initial guess (your hand calibrated values are a good start)
# to_model    : maps the solver's unconstrained variables z into parameters θ
# from_model  : the inverse map, θ -> z
#
# The transformations keep parameters in their admissible range while the
# solver searches freely over the real line (exp for positive parameters,
# logistic for probabilities). Residuals are in relative terms, so moments
# of different magnitudes are weighted comparably.

logistic(z) = 1 / (1 + exp(-z))
logit(x) = log(x / (1 - x))

function calibrate(moments, targets, θ0; to_model = identity, from_model = identity,
                   ftol = 1e-10, show_trace = false)
    function resid!(F, z)
        F .= (moments(to_model(z)) .- targets) ./ targets
    end
    sol = nlsolve(resid!, from_model(θ0); method = :trust_region,
                  ftol = ftol, show_trace = show_trace)
    converged(sol) || @warn "Solver did not converge. Try another initial guess."
    θ = to_model(sol.zero)
    return θ, moments(θ), sol
end

# 4. Example: choose c and α to match a job finding rate of 50 % and an
#    unemployment rate of 25 %.

p0 = mccall_params()
println("Reservation wage at QuantEcon defaults: ", round(solve_mccall(p0).w_bar_grid, digits = 4))

model_moments(θ) = mccall_moments(mccall_params(c = θ[1], α = θ[2]))
targets = [0.50, 0.25]
to_model(z) = [exp(z[1]), logistic(z[2])]      # c > 0, α in (0, 1)
from_model(θ) = [log(θ[1]), logit(θ[2])]

θ, m, sol = calibrate(model_moments, targets, [14.0, 0.2];
                      to_model = to_model, from_model = from_model)
println("Calibrated c = ", round(θ[1], digits = 4), ", α = ", round(θ[2], digits = 4))
println("Model moments: ", round.(m, digits = 6), "   targets: ", targets)

# Note on the initial guess: at c = 6 almost every offer is accepted, so the
# job finding rate hardly reacts to c and the solver has no slope to work with.
# Start from values where each moment responds to its parameter.

# 5. Your project: three parameters, three moments
#
# Replace model_moments by a function that calls your existing solver and
# returns the three moments, then call calibrate in the same way:
#
# function project_moments(θ)
#     λ, μx, σx = θ
#     # ... solve the model with these parameters (your code) ...
#     return [job_finding_rate, median_wage / smic, share_at_smic]
# end
#
# targets = [0.0999, 1.6, 0.124]
# to_model(z)   = [logistic(z[1]), z[2], exp(z[3])]    # λ in (0, 1), σx > 0
# from_model(θ) = [logit(θ[1]), θ[2], log(θ[3])]
# θ, m, sol = calibrate(project_moments, targets, [0.171, 0.834, 0.3675];
#                       to_model = to_model, from_model = from_model)
