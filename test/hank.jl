using Pkg
using Plots
Pkg.activate(".")
using SSJ

include("../src/hetblocks/hh_labor.jl")

println(hh_labor)
println(hh_labor.inputs)
println(hh_labor.outputs)
println(hh_labor.internals)

function make_grid(; ρ_e, σ_e, nE, amin, amax, nA)
    e_grid, pi_e, Pi = markov_rouwenhorst(ρ_e, σ_e, nE)
    a_grid = agrid(amax, nA; amin=amin)
    return e_grid, pi_e, Pi, a_grid
end

function transfers(; pi_e, Div, Tax, e_grid)
    tax_rule, div_rule = e_grid, e_grid 
    div = Div ./ sum(pi_e .* div_rule) .* div_rule
    tax = Tax ./ sum(pi_e .* tax_rule) .* tax_rule
    T = div .- tax
    return (T,)
end

function wages(; w, e_grid)
    we = w * e_grid
    return (we,)
end

hh1 = add_hetinputs(hh_labor, [make_grid, transfers, wages])
println(hh1)
println("Inputs: $(hh1.inputs)")

function labor_supply(; n, e_grid)
    ne = e_grid .* n
    return (ne,)
end

hh_ext = add_hetoutputs(hh1, [labor_supply])

println(hh_ext)
println("Outputs: $(hh_ext.outputs)")

function _firm(; Y, w, Z, π, μ, κ)
    L = Y / Z
    Div = Y - w * L - μ/(μ-1)/(2*κ) * apply(1+π, log)^2 * Y
    return L, Div
end
firm = simple(_firm)

function _monetary(; π, monpol, ϕ)
    r = (1 + monpol(-1) + ϕ * π(-1)) / (1 + π) - 1
    return (r,)
end
monetary = simple(_monetary)

function _fiscal(; r, B)
    Tax = r * B
    return (Tax,)
end
fiscal = simple(_fiscal)

function _mkt_clearing(; A, NE, C, L, Y, B, π, μ, κ)
    asset_mkt = A - B
    labor_mkt = NE - L
    goods_mkt = Y - C - μ/(μ-1)/(2*κ) * apply(1+π, log)^2 * Y
    return asset_mkt, labor_mkt, goods_mkt
end
mkt_clearing = simple(_mkt_clearing)

function _nkpc_ss(; Z, μ)
    w = Z / μ
    return (w,)
end
nkpc_ss = simple(_nkpc_ss)

blocks_ss = [hh_ext, firm, monetary, fiscal, mkt_clearing, nkpc_ss]

hank_ss = create_model(blocks_ss; name="One-asset HANK SS")

println(hank_ss)
println("Inputs: $(hank_ss.inputs)")

calibration = Dict(
    "eis" => 0.5,
    "ν" => 0.5,
    "ρ_e" => 0.966,
    "σ_e" => 0.5,
    "nE" => 7,
    "amin" => 0.0,
    "amax" => 150.0,
    "nA" => 500,
    "Y" => 1.0,
    "Z" => 1.0,
    "π" => 0.0,
    "μ" => 1.2,
    "κ" => 0.1,
    "monpol" => 0.005,
    "ϕ" => 1.5,
    "B" => 5.6
)

unknowns_ss = Dict("β" => 0.986, "φ" => 0.8)
targets_ss = Dict("asset_mkt" => 0.0, "labor_mkt" => 0.0)

ss0 = solve_steady_state(hank_ss, calibration, unknowns_ss, targets_ss; solver="hybr")

println("Asset market clearing: $(ss0["asset_mkt"])")
println("Labor market clearing: $(ss0["labor_mkt"])")
println("Goods market clearing: $(ss0["goods_mkt"])")

plot(ss0.internals["hh"]["a_grid"], ss0.internals["hh"]["n"]', legend=false, linewidth=2.5)
xlabel!("Assets")
ylabel!("Labor supply")
savefig("test/figures/one_asset_figures/hank_steady_state.pdf")

function _nkpc(; π, w, Z, Y, r, μ, κ)
    nkpc_res = κ * (w / Z - 1 / μ) + Y(+1) / Y * apply(1+π(+1), log) / (1 + r(+1)) - apply(1+π, log)
    return (nkpc_res,)
end
nkpc = simple(_nkpc)

blocks = [hh_ext, firm, monetary, fiscal, mkt_clearing, nkpc]
hank = create_model(blocks; name="One-asset HANK")

for block ∈ hank.blocks
    println(block)
end

ss = steady_state(hank, ss0)

for k ∈ keys(ss0)
    @assert all(ss[k] .- ss0[k] .< 1e-8)
end

T = 300
exogenous = ["monpol", "Z"]
unknowns = ["π", "w", "Y"]
targets = ["nkpc_res", "asset_mkt", "labor_mkt"]

G = solve_jacobian(hank, ss, unknowns, targets, exogenous; T=T)
println(G)

ρs = [0.2, 0.4, 0.6, 0.8, 0.9]'

dmonpol = -0.0025 .* ρs .^ collect(0:T-1)
dπ = G["π"]["monpol"] * dmonpol

plot(10000 .* dπ[1:21, :], legend=false, linewidth=2.5)
title!("Inflation responses to monetary policy shocks")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/one_asset_figures/hank_inflation.pdf")
