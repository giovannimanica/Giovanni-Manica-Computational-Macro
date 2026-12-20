# Figures and tables of the write-up. Each function takes results computed in run_all.jl
# and writes one file to output/.

"Continuity check: moments against λ (top row) and σx (bottom row), smooth vs hard rule."
function continuity_figure(sweeps, cal, path)
    panels = []
    for sw in sweeps
        calibrated = sw.name == :λ ? cal.λ : cal.σx
        for (f, lab) in [(:p, "job-finding rate"), (:median_wage, "median wage / SMIC"),
            (:share_at_smic, "share at the SMIC")]
            pl = plot(sw.grid, [getfield(e, f) for e in sw.hard]; label = "hard accept/reject rule",
                lw = 2, ls = :dash, xlabel = string(sw.name), title = lab, titlefontsize = 10, legend = :topright)
            plot!(pl, sw.grid, [getfield(e, f) for e in sw.smooth]; label = "smooth (τ0 = 0.3)", lw = 2)
            vline!(pl, [calibrated]; color = :gray, ls = :dot, label = "")
            push!(panels, pl)
        end
    end
    for pl in panels[2:end]                     # one legend is enough
        plot!(pl; legend = false)
    end
    plot(panels...; layout = (2, 3), size = (900, 540), legendfontsize = 7, tickfontsize = 7,
        guidefontsize = 9,
        left_margin = 4Plots.mm, bottom_margin = 5Plots.mm)
    savefig(path * ".pdf")
    return savefig(path * ".png")
end

"SMIC experiment: unemployment and gain per promotion, grid fixed vs renegotiated."
function experiment_figure(exp_res, ind, keys, path)
    all_runs = [e for k in keys for e in [exp_res[k].fixed; exp_res[k].renegotiated]]
    rows = [(:u, "unemployment (%)", 100 * maximum(e.u for e in all_runs)),
        (:step_gain, "gain per promotion (%)", 100 * maximum(e.step_gain for e in all_runs))]
    figs = []
    for (row, (f, lab, top)) in enumerate(rows), key in keys

        r = exp_res[key]
        pl = plot(100 .* r.increases, [100 * getfield(e, f) for e in r.fixed]; label = "grid fixed",
            lw = 2, title = "$(ind[key].label): $lab", titlefontsize = 10,
            ylims = (0, 1.05top), xlabel = row == 2 ? "SMIC increase (%)" : "")
        plot!(pl, 100 .* r.increases, [100 * getfield(e, f) for e in r.renegotiated];
            label = "grid renegotiated", lw = 2, ls = :dash)
        # the SMIC increase at which the SMIC reaches the first level of the grid
        vline!(pl, [100 * (ind[key].setup.floors[1] - 1)]; color = :gray, ls = :dot, label = "")
        push!(figs, pl)
    end
    plot(figs...; layout = (2, length(keys)), size = (900, 600), legend = :topleft,
        legendfontsize = 7, left_margin = 4Plots.mm, bottom_margin = 4Plots.mm)
    savefig(path * ".pdf")
    return savefig(path * ".png")
end

"The experiment of one industry as a CSV table, one row per SMIC increase."
function experiment_table(r, path)
    open(path, "w") do io
        println(io, "smic_increase,u_fixed,u_renegotiated,created_fixed,created_renegotiated,",
            "gain_fixed,gain_renegotiated,at_floor_fixed,at_floor_renegotiated")
        for (d, f, n) in zip(r.increases, r.fixed, r.renegotiated)
            println(io,
                join(
                    [d, f.u, n.u, f.created, n.created, f.step_gain, n.step_gain,
                        f.share_at_floor, n.share_at_floor], ","))
        end
    end
end

"Calibration table in LaTeX: parameter, value, target, model."
function calibration_table(path; α_cal, flows, T, cal, agg)
    open(path, "w") do io
        println(io, "\\begin{tabular}{llll}\n\\toprule\nParameter & Value & Target & Model \\\\\n\\midrule")
        println(io, "\$\\alpha\$ & ", @sprintf("%.5f", α_cal), " & E\$\\to\$U ", pc(flows.p_EU, 3),
            "\\,\\% / month & closed form \\\\")
        println(io, "\$\\lambda\$ & ", f3(cal.λ), " & U\$\\to\$E ", pc(T.p_UE, 2), "\\,\\% / month & ",
            pc(agg.p, 2), "\\,\\% \\\\")
        println(io, "\$\\mu_x\$ & ", f3(cal.μx), " & median wage ", f3(1 / T.smic_over_median),
            " \$\\times\$ SMIC & ", f3(agg.median_wage), " \\\\")
        println(io, "\$\\sigma_x\$ & ", f3(cal.σx), " & ", pc(T.share_at_smic), "\\,\\% at the SMIC & ",
            pc(agg.share_at_smic), "\\,\\% \\\\")
        println(io, "\\midrule\nNot targeted & & unemployment ", pc(T.unemployment_rate), "\\,\\% & ",
            pc(agg.u), "\\,\\% \\\\")
        println(io, "\\bottomrule\n\\end{tabular}")
    end
end

"Simulation check in LaTeX: formula against simulated mean (standard error across seeds)."
function simulation_table(path, rows)
    open(path, "w") do io
        println(io, "\\begin{tabular}{llr ll ll ll}\n\\toprule")
        println(io, " & & & \\multicolumn{2}{c}{Unemployment} & \\multicolumn{2}{c}{Paid a floor} ",
            "& \\multicolumn{2}{c}{On level 1} \\\\")
        println(io, "Industry & Quartile & \$x\$ & formula & simulated & formula & simulated & formula & simulated \\\\")
        println(io, "\\midrule")
        pm(z) = f4(z.mean) * " (" * f4(z.se) * ")"
        for r in rows
            println(io, r.label, " & ", Int(100r.q), "\\,\\% & ", f3(r.x), " & ", f4(r.u), " & ", pm(r.sim.u),
                " & ", f4(r.at_floor), " & ", pm(r.sim.at_floor), " & ", f4(r.level1), " & ",
                pm(r.sim.level1), " \\\\")
        end
        println(io, "\\bottomrule\n\\end{tabular}")
    end
end

"Every number the write-up quotes, as a LaTeX macro: \\input{output/numbers.tex}."
function numbers_file(path, numbers)
    open(path, "w") do io
        for (name, val) in numbers
            println(io, "\\newcommand{\\", name, "}{", val, "}")
        end
    end
end

# Number formats used in the output
f3(x) = @sprintf("%.3f", x)
f4(x) = @sprintf("%.4f", x)
pc(x, d = 1) = @sprintf("%.*f", d, 100x)    # a share, in percent
