using Pkg
using Plots
Pkg.activate(".")
using SSJ

function household_init(;a_grid, e_grid, r, w, eis)
    coh = ((1+r)* reshape(a_grid, 1, size(a_grid)...)) .+ (w * reshape(e_grid, size(e_grid)..., 1))
    Va = (1 + r) * (0.1 * coh).^(-1 / eis)
    return (Va,)
end

function _household(; Va_p, a_grid, e_grid, r, w, β, eis)
    uc_nextgrid = β * Va_p
    c_nextgrid = uc_nextgrid.^(-eis)
    coh = ((1 + r) * reshape(a_grid, 1, size(a_grid)...)) .+ (w * reshape(e_grid, size(e_grid)..., 1))
    a = interpolate_y(c_nextgrid .+ a_grid', coh, a_grid)
    setmin(a, a_grid[1])
    c = coh - a
    Va = (1 + r) * c.^(-1 / eis)
    return Va, a, c
end

household = het(_household; exogenous = "Pi", policy = "a", backward = "Va", backward_init = household_init)

println("HA Household Block: $household")
println()
println("Inputs to Household: $(household.inputs)")
println("Outputs to Household: $(household.outputs)")
println("Internals to Household: $(household.internals)")
println()

function make_grid(; rho_e, sd_e, nE, amin, amax, nA)
    e_grid, _, Pi = markov_rouwenhorst(rho_e, sd_e, nE)
    a_grid  = agrid(amax, nA; amin=amin)
    return e_grid, Pi, a_grid
end

household_ext = add_hetinputs(household, [make_grid])

println("Extended HA Household Block: $household_ext")
println("Inputs to Extended HH: $(household_ext.inputs)")
println()

function _firm(; K, L, Z, α, δ)
    r = α * Z * (K(-1) / L)^(α - 1) - δ
    w = (1 - α) * Z * (K(-1) / L)^α
    Y = Z * K(-1)^α * L^(1 - α)
    return (r, w, Y)
end
firm = simple(_firm)

println("Firm Block: $firm")
println()
println("Inputs to Firm: $(firm.inputs)")
println("Outputs to Firm: $(firm.outputs)")
println()

function _mkt_clearing(; K, A, Y, C, δ)
    asset_mkt = A - K
    goods_mkt = Y - C - δ * K
    return (asset_mkt, goods_mkt)
end
mkt_clearing = simple(_mkt_clearing)

println("Clearing Block: $mkt_clearing")
println()
println("Inputs to Clearing: $(mkt_clearing.inputs)")
println("Outputs to Clearing: $(mkt_clearing.outputs)")
println()

ks = create_model([household_ext, firm, mkt_clearing]; name="Krusell-Smith")

println("Combined Block: $ks")
println()
println("Blocks in Model: $(ks.blocks)")
println("Inputs to Model: $(ks.inputs)")
println("Outputs to Model: $(ks.outputs)")
println()

calibration = Dict("eis"=> 1., "δ"=> 0.025, "α"=> 0.11, "rho_e"=> 0.966, "sd_e"=> 0.5, "L"=> 1.0, "nE"=> 7., "nA"=> 500., "amin"=> 0., "amax"=> 200.)
unknowns_ss = Dict("β"=> 0.98, "Z"=> 0.85, "K"=> 3.)
targets_ss = Dict("r"=> 0.01, "Y"=> 1., "asset_mkt"=> 0.)

ss = solve_steady_state(ks, calibration, unknowns_ss, targets_ss; solver="hybr")
println(ss)
println()

plot(ss.internals["household"]["a_grid"], ss.internals["household"]["c"]', linewidth=2.5, legend=false)
title!("Consumption versus assets at each skill level")
ylabel!("Consumption")
xlabel!("Assets")
savefig("test/figures/ks_figures/ks_steady_state.pdf")

#=
J_firm = jacobian(firm, ss, ["K", "Z"])
# println(J_firm)
# println(matrix(J_firm["Y"]["Z"], 3))
# println()

J_ha = jacobian(household, ss, ["r", "w"]; T=5)
# println(J_ha["C"]["r"])

T=300
J_ha = jacobian(household, ss, ["r", "w"]; T=T)

J_curlyK_K = J_ha["A"]["r"] * J_firm["r"]["K"] + J_ha["A"]["w"] * J_firm["w"]["K"]
J_curlyK_Z = J_ha["A"]["r"] * J_firm["r"]["Z"] + J_ha["A"]["w"] * J_firm["w"]["Z"]

J = deepcopy(J_firm)
K = JacobianDict(Dict("curlyK" => Dict("K" => J_curlyK_K, "Z" => J_curlyK_Z)))
merge!(J, K)

H_K = J["curlyK"]["K"] - (1. * I)(T)
H_Z = J["curlyK"]["Z"]

G = Dict("K" => - H_K \ H_Z)

G["r"] = J["r"]["Z"] + J["r"]["K"] * G["K"]
G["w"] = J["w"]["Z"] + J["w"]["K"] * G["K"]
G["Y"] = J["Y"]["Z"] + J["Y"]["K"] * G["K"]

G["C"] = J_ha["C"]["r"] * G["r"] + J_ha["C"]["w"] * G["w"]
=#

T=300
inputs = ["Z"]
unknowns = ["K"]
targets = ["asset_mkt"]

G2 = solve_jacobian(ks, ss, unknowns, targets, inputs; T=T)

ρs = [0.2, 0.4, 0.6, 0.8, 0.9]'
dZ = 0.01 .* ss["Z"] .* ρs .^ (reshape(collect(0:T-1), (T, 1))) 
dr = G2["r"]["Z"] * dZ

plot(10000 * dr[1:50, :], legend=false, linewidth=2.5)
title!("r response to 1% Z news shocks for ρ = 0.2, ..., 0.9")
ylabel!("bp deviation from ss")
xlabel!("quarters")
savefig("test/figures/ks_figures/ks_interest.pdf")

dZ = 0.01 .* (collect(0:T-1) .== [5, 10, 15, 20, 25]')
dK = G2["K"]["Z"] * dZ

plot(10000 .* dK[1:50, :], legend=false, linewidth=2.5)
title!("K response to 1% Z news shocks for t = 5, ..., 25")
ylabel!("bp deviation from ss")
xlabel!("quarters")
savefig("test/figures/ks_figures/ks_capital.pdf")
