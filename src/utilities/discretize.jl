using LinearAlgebra
using Ranges
using Interpolations
using Random, Distributions
using Statistics

""" Grids """

"""
Constructs an asset grid between 'amin' and 'amax' with 'n' points using a double-exponential transformation.
Results in a grid denser near 'amin'.
"""
function asset_grid(amin, amax, n)
    ubar = log(1 + log(1 + amax - amin))
    u_grid = range(0, ubar, n)
    return amin .+ exp.(exp.(u_grid) .- 1) .- 1
end

"""
Logarithmically spaced grid between 'amin' and 'amax' with 'n' points.
More resolution at lower values, but evenly spaced in logs.
"""
function agrid(amax, n; amin=0)
    pivot = abs(amin) + 0.25
    a_grid = exp10.(range(log10(amin + pivot), log10(amax + pivot), length=Int(n))) .- pivot
    a_grid[1] = amin
    return a_grid
end

"""
Legacy grid from previous codebases, included for result comparability.

Nonlinear log-spaced asset grid with adjustable shape parameter 'frac'.

"""
function agrid_old(amax, N, amin=0, frac=1/25)
    apivot = (1 + amin)^(1 - frac)*(1 + amax)^frac - 1
    a_old = exp10.(range(log10(amin + apivot), log10(amax + apivot), length=N)) .- apivot
    a_old[1] = amin
    return a_old
end

"""
Nonlinear grid between 'amin' and 'amax' with 'n' points, controlled by shape parameter 'phi'.

Useful for models with nonconvexities near borrowing limits.

"""


function nonlinspace(amax, n, phi, amin=0)
    a_grid = zeros(n)
    a_grid[1] = amin
    for i in 2:n
        a_grid[i] = a_grid[i-1] + (amax - a_grid[i-1]) / (n-i)^phi
    end
    return a_grid
end

""" Markov Chains """

""" Compute stationary distribution of a Markov transition matrix 'Pi'. """
function stationary(Pi::AbstractArray, pi_seed=nothing, tol=1E-11, maxit=10000)
    if isnothing(pi_seed)
        _pi = ones(size(Pi,1)) ./ size(Pi,1)
    else
        _pi = pi_seed
    end

    does_break = false
    for it in 1:maxit
        pi_new = Pi' * _pi
        if maximum(abs.(pi_new - _pi)) < tol
            does_break = true
            break
        end
        _pi = pi_new
    end

    if !does_break
        error("No convergence after max forward iterations")
    end

    return _pi
end

""" Mean of discretized random variable with support x and probability mass function pi """
function mean(x, _pi)
    return sum(_pi .* x)
end

""" Variance of discretized random variable with support x and probability mass function _pi """
function variance(x, _pi)
    return sum(_pi .* (x .- sum(_pi .* x)).^2)
end

""" Standard deviation of discretized random variable with support x and probability mass function pi """
function std(x, _pi)
    return sqrt(variance(x, _pi))
end

""" Covariance of two discretized random variables with supports x and y common pmf pi """
function cov(x,y,_pi)
    return sum(_pi .* (x .- mean(x, _pi)) .* (y .- mean(y,_pi)))
end

""" Correlation of two discretized random variables with supports x and y common pmf pi """
function corr(x,y,_pi)
    return cov(x,y,_pi) / ((std(x,_pi) * std(y,_pi)))
end

"""Tauchen method for discretizing AR(1) s_t = rho*s_(t-1) + eps_t.

    Parameters
    ----------
    rho   : scalar, persistence
    sigma : scalar, unconditional sd of s_t
    N     : int, number of states in discretized Markov process
    m     : scalar, discretized s goes from approx -m*sigma to m*sigma

    Returns
    ----------
    y  : array (N), states proportional to exp(s) s.t. E[y] = 1
    pi : array (N), stationary distribution of discretized process
    Pi : array (N*N), Markov matrix for discretized process
    """
function markov_tauchen(rho, sigma, N=7, m=3, normalize=true)

    s = range(-m, m, N)
    ds = s[2] - s[1]
    sd_innov = sqrt(1 - rho^2)


    Pi =Array{Float64}(undef, N, N)
    Pi[:,1] = cdf.(Normal(0, sd_innov), s[1] .- rho .* s .+ ds / 2)
    Pi[:,end] = 1 .- cdf.(Normal(0, sd_innov), s[end] .- rho .* s .- ds / 2)

    for j in 2:N-1
        Pi[:,j] = cdf.(Normal(0,sd_innov), s[j] .- rho .* s .+ ds / 2) .- cdf.(Normal(0,sd_innov),s[j] .- rho .* s .- ds / 2)
    end


    _pi = stationary(Pi)
    s *= (sigma / sqrt(variance(s, _pi)))

    if normalize
        y = exp.(s) ./ sum(_pi .* exp.(s))
    else
        y = s
    end
    return y, _pi, Pi
end

"""
Rouwenhorst method for discretizing AR(1) process, robust for high persistence.

Arguments:
- rho: Persistence (scalar)
- sigma: Std. dev. of stationary distribution (scalar)
- N: Number of states

Returns:
- y: Normalized states (e.g., productivity terms)
- _pi: Stationary distribution
- Pi: Transition matrix
"""

function markov_rouwenhorst(rho, sigma, N=7)
    """Rouwenhorst method analog to markov_tauchen"""

    N = Int(N)
    p = (1 + rho) / 2
    Pi = [p 1-p; 1-p p]

    for n in 3:N
        P1, P2, P3, P4 = (zeros(n,n) for _ in 1:4)
        P1[1:end-1, 1:end-1] = p .* Pi
        P2[1:end-1, 2:end] = (1 - p) .* Pi
        P3[2:end, 1:end-1] = (1 - p) .* Pi
        P4[2:end, 2:end] = p .* Pi
        Pi = P1 + P2 + P3 + P4
        Pi[2:end-1,:] = Pi[2:end-1,:] ./ 2
    end


    _pi = stationary(Pi)
    s = range(-1, 1, N)
    s = s * (sigma / sqrt(variance(s, _pi)))
    y = exp.(s) ./ sum(_pi .* exp.(s))
    return y, _pi, Pi
end
