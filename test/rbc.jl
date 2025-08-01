using Pkg
using Plots
Pkg.activate(".")
using SSJ

function _firm(; K, L, Z, α, δ)
    r = α * Z * (K(-1) / L)^(α - 1) - δ
    w = (1 - α) * Z * (K(-1) / L)^α
    Y = Z * K(-1)^α * L^(1 - α)
    return (r, w, Y)
end
firm = simple(_firm)

function _household(; K, L, w, eis, ν, ϕ, δ)
    C = (w / (ϕ * L^ν))^eis
    I = K - (1 - δ) * K(-1)
    return C, I
end
household = simple(_household)

function _mkt_clearing(; r, C, Y, I, K, L, w, eis, β)
    goods_mkt = Y - C - I
    euler = C^(-1 / eis) - β * (1 + r(+1)) * C(+1)^(-1 / eis)
    walras = C + K - (1 + r) * K(-1) - w * L
    return goods_mkt, euler, walras
end
mkt_clearing = simple(_mkt_clearing)

println(firm)
println("Inputs: $(firm.inputs)")
println("Outputs: $(firm.outputs)")
println()

println(household)
println("Inputs: $(household.inputs)")
println("Outputs: $(household.outputs)")
println()

println(mkt_clearing)
println("Inputs: $(mkt_clearing.inputs)")
println("Outputs: $(mkt_clearing.outputs)")
println()


rbc = create_model([firm, household, mkt_clearing]; name="RBC")

println(rbc)
println("Blocks: $(rbc.blocks)")
println()


private = combine([firm, household]; name="Private sector")
rbc2 = combine([private, mkt_clearing]; name="Nested RBC")

println(rbc2)
println("Blocks of RBC: $(rbc2.blocks)")
println("Blocks of Private sector: $(private.blocks)")
println()

calibration = Dict{String, Float64}(
    "L" => 1.0,
    "Z" => 1.0,
    "r" => 0.01,
    "eis" => 1.0,
    "ν" => 1.0,
    "δ" => 0.025,
    "α" => 0.11
)

unknowns_ss = Dict{String, Float64}(
    "ϕ" => 0.9,
    "β" => 0.99,
    "K" => 2.0,
    "Z" => 1.0
)

targets_ss = Dict{String, Float64}(
    "goods_mkt" => 0.0,
    "r" => 0.01,
    "euler" => 0.0,
    "Y" => 1.0
)

ss = solve_steady_state(rbc, calibration, unknowns_ss, targets_ss; solver="hybr")
println("Steady State: ", ss.toplevel)
println()

unknowns = ["K", "L"]
targets = ["euler", "goods_mkt"]
inputs = ["Z"]

G = solve_jacobian(rbc, ss, unknowns, targets, inputs; T=300)
println()

T, impact, ρ, news1, news2, news3, news4 = 300, 0.01, 0.8, 5, 10, 15, 20
dZ = zeros(T, 5)
dZ[:, 1] = impact * ss["Z"] * ρ.^(collect(0:T-1))
dZ[:, 2] = vcat(zeros(news1), dZ[1:end-news1, 1])
dZ[:, 3] = vcat(zeros(news2), dZ[1:end-news2, 1])
dZ[:, 4] = vcat(zeros(news3), dZ[1:end-news3, 1])
dZ[:, 5] = vcat(zeros(news4), dZ[1:end-news4, 1])

dC = 100 * G["C"]["Z"] * dZ / ss["C"]
dI = 100 * G["I"]["Z"] * dZ / ss["I"]
dY = 100 * G["Y"]["Z"] * dZ / ss["Y"]
dr = 100 * G["r"]["Z"] * dZ / ss["r"]
dw = 100 * G["w"]["Z"] * dZ / ss["w"]

plot(100 * dZ[1:50, 1], label="regular shock", linewidth=2.5)
plot!(100 * dZ[1:50, 2], label="news shock (t=5)", linewidth=2.5)
plot!(100 * dZ[1:50, 3], label="news shock (t=10)", linewidth=2.5)
plot!(100 * dZ[1:50, 4], label="news shock (t=15)", linewidth=2.5)
plot!(100 * dZ[1:50, 5], label="news shock (t=20)", linewidth=2.5)
title!("Standard and News TFP shocks")
ylabel!("% deviation from ss")
xlabel!("quarters")
savefig("test/figures/rbc_figures/rbc_newsshock.pdf")

plot(dC[1:50, 1], label="regular shock", linewidth=2.5)
plot!(dC[1:50, 2], label="news shock (t=5)", linewidth=2.5)
plot!(dC[1:50, 3], label="news shock (t=10)", linewidth=2.5)
plot!(dC[1:50, 4], label="news shock (t=15)", linewidth=2.5)
plot!(dC[1:50, 5], label="news shock (t=20)", linewidth=2.5)
plot!(title="Consumption response to TFP shocks", ylabel="% deviation from ss", xlabel="quarters", legend=:topright)
savefig("test/figures/rbc_figures/rbc_consshock.pdf")

plot(dI[1:50, 1], label="regular shock", linewidth=2.5)
plot!(dI[1:50, 2], label="news shock (t=5)", linewidth=2.5)
plot!(dI[1:50, 3], label="news shock (t=10)", linewidth=2.5)
plot!(dI[1:50, 4], label="news shock (t=15)", linewidth=2.5)
plot!(dI[1:50, 5], label="news shock (t=20)", linewidth=2.5)
plot!(title="Investment response to TFP shocks", ylabel="% deviation from ss", xlabel="quarters", legend=:topright)
savefig("test/figures/rbc_figures/rbc_invshock.pdf")

plot(dY[1:50, 1], label="regular shock", linewidth=2.5)
plot!(dY[1:50, 2], label="news shock (t=5)", linewidth=2.5)
plot!(dY[1:50, 3], label="news shock (t=10)", linewidth=2.5)
plot!(dY[1:50, 4], label="news shock (t=15)", linewidth=2.5)
plot!(dY[1:50, 5], label="news shock (t=20)", linewidth=2.5)
plot!(title="Output response to TFP shocks", ylabel="% deviation from ss", xlabel="quarters", legend=:topright)
savefig("test/figures/rbc_figures/rbc_outshock.pdf")

plot(dr[1:50, 1], label="regular shock", linewidth=2.5)
plot!(dr[1:50, 2], label="news shock (t=5)", linewidth=2.5)
plot!(dr[1:50, 3], label="news shock (t=10)", linewidth=2.5)
plot!(dr[1:50, 4], label="news shock (t=15)", linewidth=2.5)
plot!(dr[1:50, 5], label="news shock (t=20)", linewidth=2.5)
plot!(title="Interest rate response to TFP shocks", ylabel="% deviation from ss", xlabel="quarters", legend=:topright)
savefig("test/figures/rbc_figures/rbc_rateshock.pdf")

plot(dw[1:50, 1], label="regular shock", linewidth=2.5)
plot!(dw[1:50, 2], label="news shock (t=5)", linewidth=2.5)
plot!(dw[1:50, 3], label="news shock (t=10)", linewidth=2.5)
plot!(dw[1:50, 4], label="news shock (t=15)", linewidth=2.5)
plot!(dw[1:50, 5], label="news shock (t=20)", linewidth=2.5)
plot!(title="Wage response to TFP shocks", ylabel="% deviation from ss", xlabel="quarters", legend=:topright)
savefig("test/figures/rbc_figures/rbc_wageshock.pdf")

news_Z_shock_path = Dict("Z" => dZ[:, 3])
td_nonlin = solve_impulse_nonlinear(rbc, ss, unknowns, targets, news_Z_shock_path)

dC_nonlin = td_nonlin["C"]
dC_nonlin_scaled = dC_nonlin / ss["C"] * 100

plot(dC[1:50, 3], label = "linear", linewidth = 2.5)
plot!(dC_nonlin_scaled[1:50], label = "nonlinear", linestyle = :dash, linewidth = 2.5)
title!("Nonlinear consumption response to 1% TFP news shock")
ylabel!("% deviation from ss")
xlabel!("quarters")
savefig("test/figures/rbc_figures/rbc_nonlin_impulse.pdf")
