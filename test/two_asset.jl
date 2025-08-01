using Pkg
using Plots
Pkg.activate(".")
using SSJ

function _pricing_solved(; π, mc, r, Y, κp, μp)
    nkpc = κp * (mc - 1 / μp) + Y(+1) / Y * apply(1 + π(+1), log) / (1 + r(+1)) - apply(1 + π, log)
    return (nkpc,)
end
pricing_solved = solved(_pricing_solved, Dict("π" => 0.0), ["nkpc"]; solver="brentq")

function _arbitrage_solved(; div, p, r)
    equity = div(+1) + p(+1) - p * (1 + r(+1))
    return (equity,)
end
arbitrage_solved = solved(_arbitrage_solved, Dict("p" => 10.0), ["equity"]; solver="brentq")

function _labor(; Y, w, K, Z, α)
    N = (Y / Z / K(-1)^α)^(1 / (1 - α))
    mc = w * N / (1 - α) / Y
    return N, mc
end
labor = simple(_labor)

function _investment(; Q, K, r, N, mc, Z, δ, ϵI, α, rinv_shock)
    inv = (K / K(-1) - 1) / (δ * ϵI) + 1 - Q
    val = α * Z(+1) * (N(+1) / K)^(1 - α) * mc(+1) - (K(+1)/K - (1-δ) + (K(+1)/K - 1)^2 / (2*δ*ϵI)) + K(+1)/K * Q(+1) - (1+r(+1)+ rinv_shock) * Q 
    return inv, val
end
investment = simple(_investment)

production = combine([labor, investment])

production_solved = solved(production, Dict("Q" => 1.0, "K" => 10.0), ["inv", "val"]; solver="broyden_custom")

function make_grids(; bmax, amax, kmax, nB, nA, nK, nZ, ρ_z, σ_z)
    b_grid = agrid(bmax, nB)
    a_grid = agrid(amax, nA)
    k_grid = copy(reverse(agrid(kmax, nK)))
    e_grid, _, Pi = markov_rouwenhorst(ρ_z, σ_z, nZ)
    return b_grid, a_grid, k_grid, e_grid, Pi
end

function income(; e_grid, τ, w, N)
    z_grid = (1 - τ) .* w .* N .* e_grid
    return (z_grid,)
end

include("../src/hetblocks/hh_twoasset.jl")

hh_ext = add_hetinputs(hh_twoasset, [income, make_grids])

function _dividend(; Y, w, N, K , π, μp, κp, δ, ϵI)
    ψp = μp / (μp - 1) / 2 / κp * apply(1 + π, log)^2 * Y
    k_adjust = K(-1) * (K / K(-1) - 1)^2 / (2 * δ * ϵI)
    I = K - (1 - δ) * K(-1) + k_adjust
    div = Y - w * N - I - ψp
    return ψp, I, div
end
dividend = simple(_dividend)

function _taylor(; monpol, π, ϕ)
    i = monpol + ϕ * π
    return (i,)
end
taylor = simple(_taylor)

function _fiscal(; r, w, N, G, Bg)
    τ = (r * Bg + G) / w / N
    return (τ,)
end
fiscal = simple(_fiscal)

function _share_value(; p, tot_wealth, Bh)
    pshare = p / (tot_wealth - Bh)
    return (pshare,)
end
share_value = simple(_share_value)

function _finance(; i, p, π, r, div, ω, pshare)
    rb = r - ω
    ra = pshare(-1) * (div + p) / p(-1) + (1 - pshare(-1)) * (1 + r) - 1
    fisher = 1 + i(-1) - (1 + r) * (1 + π)
    return rb, ra, fisher
end
finance = simple(_finance)

function _wage(; π, w)
    πw = (1 + π) * w / w(-1) - 1
    return (πw,)
end
wage = simple(_wage)

function _unions(; πw, N, τ, w, UCE, κw, μw, φ, ν, β)
    wnkpc = κw * (φ * N ^ (1 + 1 / ν) - (1 - τ) * w * N * UCE / μw) + β * apply(1 + πw(+1), log) - apply(1 + πw, log) 
    return (wnkpc,)
end
unions = simple(_unions)

function _mkt_clearing(; p, A, B, Bg, C, I, G, Χ, ψp, ω, Y)
    wealth = A + B
    asset_mkt = p + Bg - wealth
    goods_mkt = C + I + G + Χ + ψp + ω * B - Y
    return asset_mkt, wealth, goods_mkt
end
mkt_clearing = simple(_mkt_clearing)

blocks = [hh_ext, production_solved, pricing_solved, arbitrage_solved,
    dividend, taylor, fiscal, share_value, finance, wage, unions, mkt_clearing]

hank = create_model(blocks; name="Two-asset HANK")

for block ∈ hank.blocks
    println(block)
end

function _partial_ss(; Y, N, K, r, tot_wealth, Bg, δ)
    p = tot_wealth - Bg
    mc = 1 - r * (p - K) / Y
    μp = 1 / mc
    α = (r + δ) * K / Y / mc
    Z = Y * K^(-α) * N^(α-1)
    w = mc * (1 - α) * Y / N
    return p, mc, μp, α, Z, w
end
partial_ss = simple(_partial_ss)

function _unions_ss(; τ, w, UCE, N, μw, ν)
    φ = (1 - τ) * w * UCE / μw / N^(1 + 1 / ν)
    wnkpc = φ * N^(1 + 1 / ν) - (1 - τ) * w * UCE / μw
    return φ, wnkpc
end
unions_ss = simple(_unions_ss)

blocks_ss = [hh_ext, partial_ss, unions_ss, dividend, taylor, fiscal, share_value, finance, mkt_clearing]

hank_ss = create_model(blocks_ss; name="Two-asset HANK SS")

println(hank_ss)
println("Inputs: $(hank_ss.inputs)")

calibration = Dict(
    "Y" => 1.0,
    "N" => 1.0,
    "K" => 10.0,
    "r" => 0.0125,
    "monpol" => 0.0125,
    "tot_wealth" => 14.0,
    "δ" => 0.02,
    "π" => 0.0,
    "κp" => 0.1,
    "μw" => 1.1,
    "Bh" => 1.04,
    "Bg" => 2.8,
    "G" => 0.2,
    "eis" => 0.5,
    "ν" => 1.0,
    "χ0" => 0.25,
    "χ2" => 2.0,
    "ϵI" => 4.0,
    "ω" => 0.005,
    "κw" => 0.1,
    "ϕ" => 1.5,
    "nZ" => 3,
    "nB" => 50,
    "nA" => 70,
    "nK" => 50,
    "bmax" => 50.0,
    "amax" => 4000.0,
    "kmax" => 1.0,
    "ρ_z" => 0.966,
    "σ_z" => 0.92, 
    "rinv_shock" => 0.0
)

unknowns_ss = Dict("β" => 0.976, "χ1" => 6.5)
targets_ss = Dict("asset_mkt" => 0.0, "B" => "Bh")

cali = solve_steady_state(hank_ss, calibration, unknowns_ss, targets_ss; solver="broyden_custom")

ss = steady_state(hank, cali)
println("Liquid assets: $(ss["B"])")
println("Labor market clearing: $(ss["asset_mkt"])")
println("Goods market clearing (untargeted): $(ss["goods_mkt"])")

exogenous = ["monpol", "Z", "G", "β", "μp", "μw", "rinv_shock"]
unknowns = ["r", "w", "Y"]
targets = ["asset_mkt", "fisher", "wnkpc"]
T = 300

J_ha = jacobian(hh_ext, ss, ["N", "r", "ra", "rb", "τ", "w"]; T=T)
G = solve_jacobian(hank, ss, unknowns, targets, exogenous; T=T, Js = Dict("hh" => J_ha))

D = ss.internals["hh"]["D"]
b_grid = ss.internals["hh"]["b_grid"]
a_grid = ss.internals["hh"]["a_grid"]
z_grid = ss.internals["hh"]["z_grid"]
p = ss["p"] 
w = ss["w"]
ra = ss["ra"]
rb = ss["rb"]
e_grid = ss.internals["hh"]["e_grid"]
b_eq0 = findall(b -> isapprox(b, 0.0; atol = 1e-6), b_grid)
a_eq0 = findall(a -> isapprox(a, 0.0; atol = 1e-6), a_grid)
a_geq0 = findall(a -> a > 0.0, a_grid)
b_leq0 = findall(b -> b < 0.0, b_grid)

println("NUMBER OF HOUSEHOLDS WITH b = 0: $(b_eq0)")
println("NUMBER OF HOUSEHOLDS WITH a > 0: $(a_geq0)")
println("NUMBER OF HOUSEHOLDS WITH a = 0: $(a_eq0)")
println("NUMBER OF HOUSEHOLDS WITH b < 0: $(b_leq0)")

mass_wealthy_htm = sum(D[iz, ib, ia] for iz in 1:3, ib in b_eq0, ia in a_geq0)
mass_poor_htm = sum(D[iz, ib, ia] for iz in 1:3, ib in b_eq0, ia in a_eq0)
if isempty(b_leq0)
	borrowers_share = 0.0
else
	borrowers_share = sum(D[iz, ib, ia] for iz in 1:3, ib in b_leq0, ia in a_all) / sum(D)
end

wealthy_htm_share = mass_wealthy_htm / sum(D)
poor_htm_share = mass_poor_htm / sum(D)

println("SHARE OF WEALTHY HAND-TO-MOUTH : $(wealthy_htm_share)")
println("SHARE OF POOR HAND-TO-MOUTH : $(poor_htm_share)")
println("SHARE OF BORROWERS : $(borrowers_share)")

""" Impulse response graphs here """

ρs = [0.2, 0.4, 0.6, 0.8]'

# Monetary policy shock

dmonpol = -0.0025 .* ρs .^ collect(0:T-1)
dY_monpol = 100 * G["Y"]["monpol"] * dmonpol

plot(dY_monpol[1:21, :], legend=false, linewidth=2.5)
title!("Output response to 25bp monetary policy shocks")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_monpol_figures/two_asset_output.pdf")

dC_monpol = 100 * G["C"]["monpol"] * dmonpol

plot(dC_monpol[1:21, :], legend=false, linewidth=2.5)
title!("Consumption response to 25bp monetary policy shocks")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_monpol_figures/two_asset_consumption.pdf")

dI_monpol = 100 * G["I"]["monpol"] * dmonpol

plot(dI_monpol[1:21, :], legend=false, linewidth=2.5)
title!("Investment response to 25bp monetary policy shocks")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_monpol_figures/two_asset_investment.pdf")

dr_monpol = 100 * G["r"]["monpol"] * dmonpol

plot(dr_monpol[1:21, :], legend=false, linewidth=2.5)
title!("Rate response to 25bp monetary policy shocks")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_monpol_figures/two_asset_rate.pdf")

dw_monpol = 100 * G["w"]["monpol"] * dmonpol

plot(dw_monpol[1:21, :], legend=false, linewidth=2.5)
title!("Wage response to 25bp monetary policy shocks")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_monpol_figures/two_asset_wage.pdf")

# Government spending shocks to output, consumption, investment, rate, and wage

dG = 0.001 .* ρs .^ collect(0:T-1) # 0.1% increase in gov't spending (is that the varibale? idk)
dY_G = 100 * G["Y"]["G"] * dG
dC_G = 100 * G["C"]["G"] * dG
dI_G = 100 * G["I"]["G"] * dG
dr_G = 100 * G["r"]["G"] * dG
dw_G = 100 * G["w"]["G"] * dG

plot(dY_G[1:21, :], legend = false, linewidth = 2.5)
title!("Output response to 0.1%  government spending shock")
xlabel!("quarters")
ylabel!("0.1 bp deviation from ss")
savefig("test/figures/two_asset_gov_figures/two_asset_gov_output.pdf")

plot(dC_G[1:21, :], legend=false, linewidth=2.5)
title!("Consumption response to 0.1% government spending shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_gov_figures/two_asset_gov_consumption.pdf")

plot(dI_G[1:21, :], legend=false, linewidth=2.5)
title!("Investment response to 0.1% government spending shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_gov_figures/two_asset_gov_investment.pdf")

plot(dr_G[1:21, :], legend=false, linewidth=2.5)
title!("Rate response to 0.1% government spending shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_gov_figures/two_asset_gov_rate.pdf")

plot(dw_G[1:21, :], legend=false, linewidth=2.5)
title!("Wage response to 0.1% government spending shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_gov_figures/two_asset_gov_wage.pdf")

# pricing markup shock

μp = ss["μp"]

dμp = 0.001 .* ρs .^ collect(0:T-1) 
dY_μp = 100 * G["Y"]["μp"] * dμp
dC_μp = 100 * G["C"]["μp"] * dμp
dI_μp = 100 * G["I"]["μp"] * dμp
dr_μp = 100 * G["r"]["μp"] * dμp
dw_μp = 100 * G["w"]["μp"] * dμp

plot(dY_μp[1:21, :], legend = false, linewidth = 2.5)
title!("Output response to 0.1% price markup shock")
xlabel!("quarters")
ylabel!("0.1 bp deviation from ss")
savefig("test/figures/two_asset_pm_figures/two_asset_pm_output.pdf")

plot(dC_μp[1:21, :], legend=false, linewidth=2.5)
title!("Consumption response to 0.1% price markup shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_pm_figures/two_asset_pm_consumption.pdf")

plot(dI_μp[1:21, :], legend=false, linewidth=2.5)
title!("Investment response to 0.1% price markup shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_pm_figures/two_asset_pm_investment.pdf")

plot(dr_μp[1:21, :], legend=false, linewidth=2.5)
title!("Rate response to 0.1% price markup shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_pm_figures/two_asset_pm_rate.pdf")

plot(dw_μp[1:21, :], legend=false, linewidth=2.5)
title!("Wage response to 0.1% price markup shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_pm_figures/two_asset_pm_wage.pdf")

# wage markup shock 

μw = ss["μw"]

dμw = 0.001 .* ρs .^ collect(0:T-1)
dY_μw = 100 * G["Y"]["μw"] * dμw
dC_μw = 100 * G["C"]["μw"] * dμw
dI_μw = 100 * G["I"]["μw"] * dμw
dr_μw = 100 * G["r"]["μw"] * dμw
dw_μw = 100 * G["w"]["μw"] * dμw

plot(dY_μw[1:21, :], legend = false, linewidth = 2.5)
title!("Output response to 0.1% wage markup shock")
xlabel!("quarters")
ylabel!("0.1 bp deviation from ss")
savefig("test/figures/two_asset_wm_figures/two_asset_wm_output.pdf")

plot(dC_μw[1:21, :], legend=false, linewidth=2.5)
title!("Consumption response to 0.1% wage markup shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_wm_figures/two_asset_wm_consumption.pdf")

plot(dI_μw[1:21, :], legend=false, linewidth=2.5)
title!("Investment response to 0.1% wage markup shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_wm_figures/two_asset_wm_investment.pdf")

plot(dr_μw[1:21, :], legend=false, linewidth=2.5)
title!("Rate response to 0.1% wage markup shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_wm_figures/two_asset_wm_rate.pdf")

plot(dw_μw[1:21, :], legend=false, linewidth=2.5)
title!("Wage response to 0.1% wage markup shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_wm_figures/two_asset_wm_wage.pdf")

# TFP shocks

Z = ss["Z"]

dZ = 0.001 .* ρs .^ collect(0:T-1)
dY_Z = 100 * G["Y"]["Z"] * dZ
dC_Z = 100 * G["C"]["Z"] * dZ
dI_Z = 100 * G["I"]["Z"] * dZ
dr_Z = 100 * G["r"]["Z"] * dZ
dw_Z = 100 * G["w"]["Z"] * dZ

plot(dY_Z[1:21, :], legend = false, linewidth = 2.5)
title!("Output response to 0.1% TFP shock")
xlabel!("quarters")
ylabel!("0.1 bp deviation from ss")
savefig("test/figures/two_asset_TFP_figures/two_asset_TFP_output.pdf")

plot(dC_Z[1:21, :], legend=false, linewidth=2.5)
title!("Consumption response to 0.1% TFP shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_TFP_figures/two_asset_TFP_consumption.pdf")

plot(dI_Z[1:21, :], legend=false, linewidth=2.5)
title!("Investment response to 0.1% TFP shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_TFP_figures/two_asset_TFP_investment.pdf")

plot(dr_Z[1:21, :], legend=false, linewidth=2.5)
title!("Rate response to 0.1% TFP shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_TFP_figures/two_asset_TFP_rate.pdf")

plot(dw_Z[1:21, :], legend=false, linewidth=2.5)
title!("Wage response to 0.1% TFP shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_TFP_figures/two_asset_TFP_wage.pdf")

# beta/discount factor shock 

dβ = -0.001 .* ρs .^ collect(0:T-1)

dY_β = 100 * G["Y"]["β"] * dβ
dC_β = 100 * G["C"]["β"] * dβ
dI_β = 100 * G["I"]["β"] * dβ
dr_β = 100 * G["r"]["β"] * dβ
dw_β = 100 * G["w"]["β"] * dβ

plot(dY_β[1:21, :], legend = false, linewidth = 2.5)
title!("Output response to 0.1% discount factor shock")
xlabel!("quarters")
ylabel!("0.1 bp deviation from ss")
savefig("test/figures/two_asset_beta_figures/two_asset_beta_output.pdf")

plot(dC_β[1:21, :], legend=false, linewidth=2.5)
title!("Consumption response to 0.1% discount factor shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_beta_figures/two_asset_beta_consumption.pdf")

plot(dI_β[1:21, :], legend=false, linewidth=2.5)
title!("Investment response to 0.1% discount factor shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_beta_figures/two_asset_beta_investment.pdf")

plot(dr_β[1:21, :], legend=false, linewidth=2.5)
title!("Rate response to 0.1% discount factor shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_beta_figures/two_asset_beta_rate.pdf")

plot(dw_β[1:21, :], legend=false, linewidth=2.5)
title!("Wage response to 0.1% discount factor shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_beta_figures/two_asset_beta_wage.pdf")

# investment technology shock 

drinv = -0.001 .* ρs .^ collect(0:T-1)

dY_rinv = 100 * G["Y"]["rinv_shock"] * drinv
dC_rinv = 100 * G["C"]["rinv_shock"] * drinv
dI_rinv = 100 * G["I"]["rinv_shock"] * drinv
dr_rinv = 100 * G["r"]["rinv_shock"] * drinv
dw_rinv = 100 * G["w"]["rinv_shock"] * drinv

plot(dY_rinv[1:21, :], legend = false, linewidth = 2.5)
title!("Output response to 0.1% investment technology shock")
xlabel!("quarters")
ylabel!("0.1 bp deviation from ss")
savefig("test/figures/two_asset_rinv_figures/two_asset_rinv_output.pdf")

plot(dC_rinv[1:21, :], legend=false, linewidth=2.5)
title!("Consumption response to 0.1% investment technology shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_rinv_figures/two_asset_rinv_consumption.pdf")

plot(dI_rinv[1:21, :], legend=false, linewidth=2.5)
title!("Investment response to 0.1% investment technology shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_rinv_figures/two_asset_rinv_investment.pdf")

plot(dr_rinv[1:21, :], legend=false, linewidth=2.5)
title!("Rate response to 0.1% investment technology shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_rinv_figures/two_asset_rinv_rate.pdf")

plot(dw_rinv[1:21, :], legend=false, linewidth=2.5)
title!("Wage response to 0.1% investment technology shock")
xlabel!("quarters")
ylabel!("bp deviation from ss")
savefig("test/figures/two_asset_rinv_figures/two_asset_rinv_wage.pdf")

""" values: vector of values - wealth, income consumption weights: vector of probabilities that sum to 1"""

function compute_gini(values, weights)
	idx = sortperm(values)
	sorted_values = values[idx]
	sorted_weights = weights[idx]

	cum_weights = cumsum(sorted_weights)
	cum_val_share = cumsum(sorted_weights .* sorted_values)

	total = sum(sorted_values .* sorted_weights)
	B = sum(cum_val_share .* sorted_weights)
	# S = [0.0; cum_val_share]

	return 1.0 - 2 * B / (total)
	# return 1.0 - sum(sorted_weights .* (S[1:end-1] + S[2:end])) / total
end 

# expand and reshape grids
A = reshape(a_grid, (1, 1, length(a_grid)))
B = reshape(b_grid, (1, length(b_grid), 1))
Z = reshape(z_grid, (length(z_grid), 1, 1))

A_full = repeat(A, length(z_grid), length(b_grid), 1)
B_full = repeat(B, length(z_grid), 1, length(a_grid))

a_vec = vec(A_full)
b_vec = vec(B_full)

wealth = p .* a_vec .+ b_vec 
pdf = vec(D) 

gini_wealth = compute_gini(wealth, pdf)

println("Wealth gini: ", gini_wealth)


# -Gini income- 

# labor income
labor_income = w .* Z

# capital incomes
illiquid_income = ra .* A
liquid_income = rb .* B

# compute total income
total_income = labor_income .+ illiquid_income .+ liquid_income 

income_vec = vec(total_income)
dist_vec = vec(D) # flatten

gini_income = compute_gini(income_vec, dist_vec)
println("Income Gini: ", gini_income)






