# Smoke test: numbers we know. Run from the repository root:
#   julia --project=. test/runtests.jl
# It catches the change that breaks everything; it is not a check of accuracy.

using DelimitedFiles, Distributions, NLsolve, Printf, Random, Test

module FabioSolver
include("../src/calibration_solver.jl")
end
import .FabioSolver: calibrate, logistic, logit

for f in ("model", "calibration", "checks")
    include(joinpath(@__DIR__, "..", "src", "$f.jl"))
end

@testset "smoke" begin
    # The QuantEcon lecture: reservation wage 11.8644, with both methods
    lecture = FabioSolver.mccall_params()
    @test lecture_wbar_vfi(lecture) ≈ 11.8644 atol = 1e-4
    @test FabioSolver.solve_mccall(lecture).w_bar_grid ≈ 11.8644 atol = 1e-4

    # The aggregate economy at the calibrated parameters (run_all.jl, step 3) hits the targets
    α = 0.008262798494658533
    e = economy(0.8357, 0.3718, 0.1705; α)
    @test e.p ≈ 0.0999 atol = 2e-4
    @test e.median_wage ≈ 1.6 atol = 2e-3
    @test e.share_at_smic ≈ 0.124 atol = 1e-3
end
