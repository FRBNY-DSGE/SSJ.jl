using LinearAlgebra

""" Propagates the distribution 'D' forward according to a 1D policy function. 
Uses index 'x_i' and interpolation weights 'x_pi' to linearly interpolate mass. 

Args:
 - 'D' : Distribution over '(z, x)' state space
 - 'x_i' : Integer indices for grid positions
 - 'x_pi' : Interpolation weights for 'x' dimension

Returns:
 - 'D_new' : New distribution over '(z, x)' after applying policy. 
"""
function forward_policy_1d(D, x_i, x_pi)
    nZ, nX = size(D)
    Dnew = zeros(eltype(D), size(D))
    for iz ∈ 1:nZ
        for ix ∈ 1:nX
            i = x_i[iz, ix]
            _pi  = x_pi[iz, ix]
            d = D[iz, ix]

            Dnew[iz, i] += d * _pi
            Dnew[iz, i+1] += d*(1-_pi)
        end
    end
    return Dnew
end

""" Computes the expected value of a function 'X' under a 1D policy function, using linear interpolation defined by 'x_i' and 'x_pi'. 

Args:
- 'X' : Function values over '(z, x)'
- 'x_i' : grid indices implied by the policy
- 'x_pi' : interpolation weights 

Returns:
 - 'X_new' : expected values at original grid points
"""

function expectation_policy_1d(X, x_i, x_pi)
    nZ, nX = size(X)
    Xnew = zeros(eltype(X), size(X))
    for iz ∈ 1:nZ
        for ix ∈ 1:nX
            i = x_i[iz, ix]
            _pi = x_pi[iz, ix]
            Xnew[iz, ix] = _pi * X[iz, i] + (1-_pi)*X[iz, i+1]
        end
    end
    return Xnew
end

""" Computes the first order effect of a shock to the 1D policy function on the distribution, using the ss distribution 'Dss' and shocked weights. 

Args:
 - 'Dss' : Steady-state distribution
 - 'x_i_ss' : Policy-implied indices at steady state
 - 'x_pi_shock' : First-order deviation in policy interpolation weights

Returns
 - 'Dshock' : shocked distribution (linearized effect) 
"""
function forward_policy_shock_1d(Dss, x_i_ss, x_pi_shock)
    nZ, nX = size(Dss)
    Dshock = zeros(eltype(Dss), size(Dss))
    for iz ∈ 1:nZ
        for ix ∈ 1:nX
            i = x_i_ss[iz, ix]
            dshock = x_pi_shock[iz, ix] * Dss[iz, ix]
            Dshock[iz, i] += dshock
            Dshock[iz, i+1] -= dshock
        end
    end
    return Dshock
end

""" Propagates the distribution 'D' forward according to a 2D policy function; uses bilinear interpolation across 'x' and 'y' dimensions.

Args: 
 - 'D': Distribution over '(z, x, y)'
 - 'x_i', 'y_i' : Policy-implied indices
 - 'x_pi', 'y_pi' : Interpolation weights

Returns:
 - 'Dnew' : New distribution over '(z, x, y)' after applying policy. 

"""
function forward_policy_2d(D, x_i, y_i, x_pi, y_pi)
    nZ, nX, nY = size(D)
    Dnew = zeros(eltype(D), nZ, nX, nY)
    for iz ∈ 1:nZ
        for ix ∈ 1:nX
            for iy ∈ 1:nY
                ixp = x_i[iz, ix, iy]
                iyp = y_i[iz, ix, iy]
                β = x_pi[iz, ix, iy]
                α = y_pi[iz, ix, iy]

                Dnew[iz, ixp, iyp] += α * β * D[iz, ix, iy]
                Dnew[iz, ixp+1, iyp] += α * (1- β) * D[iz, ix, iy]
                Dnew[iz, ixp, iyp+1] += (1 - α) * β * D[iz, ix, iy]
                Dnew[iz, ixp + 1, iyp + 1] += (1 - α) * (1 - β) * D[iz, ix, iy]
            end
        end
    end
    return Dnew
end

""" Computes expected value of a 3D object 'X' under a 2D policy rule, using bilinear interpolation. 

Args:
 - 'X' : Function values of '(z, x, y)'
 - 'x_i', 'y_i' : Policy-implied indices
 - 'x_pi', 'y_pi' : Interpolation weights

Returns:
 - 'Xnew' : Expected values at original grid locations. 

"""
function expectation_policy_2d(X, x_i, y_i, x_pi, y_pi)
    nZ, nX, nY = size(X)
    Xnew = zeros(eltype(X), nZ, nX, nY)
    for iz ∈ 1:nZ
        for ix ∈ 1:nX
            for iy ∈ 1:nY
                ixp = x_i[iz, ix, iy]
                iyp = y_i[iz, ix, iy]
                α = x_pi[iz, ix, iy]
                β = y_pi[iz, ix, iy]

                Xnew[iz, ix, iy] = α * β * X[iz, ixp, iyp] + α * (1 - β) * X[iz, ixp, iyp + 1] + (1 - α) * β * X[iz, ixp + 1, iyp] + (1 - α) * (1 - β) * X[iz, ixp + 1, iyp + 1]
            end
        end
    end
    return Xnew
end

""" Computes the first-order distributional response to a shock in 2D policy function. 
Applies product rule on interpolation weights and steady-state distribution 'D_ss'. 

Args:
 - 'Dss' : steady-state distribution over '(z, x, y)'
 - 'x_i_ss', 'y_i_ss' : grid indices from steady-state policy
 - 'x_pi_ss', 'y_pi_ss' : Interpolation weights at steady state
 - 'x_pi_shock', 'y_pi_shock' : Perturbation in interpolation weights

Returns:
 - 'Dshock' : Linearized effect of policy shock on the distribution
"""
function forward_policy_shock_2d(Dss, x_i_ss, y_i_ss, x_pi_ss, y_pi_ss, x_pi_shock, y_pi_shock)
    nZ, nX, nY = size(Dss)
    Dshock = zeros(eltype(Dss), nZ, nX, nY)
    for iz ∈ 1:nZ
        for ix ∈ 1:nX
            for iy ∈ 1:nY
                ixp = x_i_ss[iz, ix, iy]
                iyp = y_i_ss[iz, ix, iy]
                α = x_pi_ss[iz, ix, iy]
                β = y_pi_ss[iz, ix, iy]
                
                dα = x_pi_shock[iz, ix, iy] * Dss[iz, ix, iy]
                dβ = y_pi_shock[iz, ix, iy] * Dss[iz, ix, iy]

                Dshock[iz, ixp, iyp] += dα * β + α * dβ
                Dshock[iz, ixp + 1, iyp] += dβ * (1 - α) - β * dα
                Dshock[iz, ixp, iyp + 1] += dα * (1 - β) - α * dβ
                Dshock[iz, ixp + 1, iyp + 1] -= (dα * (1 - β) + dβ * (1 - α))
            end
        end
    end
    return Dshock
end
