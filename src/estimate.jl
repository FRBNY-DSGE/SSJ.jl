"""Functions for calculating the log likelihood of a model from its impulse responses"""

using FFTW
using LinearAlgebra

"""Part 1: Compute covariances at all lags and log likelihood."""

""" use Fast fourier transform to compute covariance function between O vars up to T-1 lags. 

Parameters:
M: array(T*O*Z), stacked impulse responses of nO variables to nZ shocks (MA(T-1)) representation)
Sigmas: array(Z), standard deviations of shocks

Returns:
Sigma: array(T*O*O), covariance function between O variables for 0, ..., T-1 lags
"""

function all_covariances(M::Array{Float64,3}, Sigmas::Vector{Float64})
	"""Use Fast Fourier Transform to compute covariance function between O vars up to T-1 lags.

        See equation (108) in appendix B.5 of paper for details.

        Parameters
        ----------
        M      : array (T*O*Z), stacked impulse responses of nO variables to nZ shocks (MA(T-1) representation)
        sigmas : array (Z), standard deviations of shocks

        Returns
        ----------
        Sigma : array (T*O*O), covariance function between O variables for 0, ..., T-1 lags
        """
	T = size(M,1)
	
	# create padded array for FFT
	M_padded = zeros(2*T-2, size(M,2), size(M,3))
	M_padded[1:T, :, :] = M

	# compute DFT along first dimension
	dft = rfft(M_padded, 1)

	# multiply by variance and compute cross products
	# broadcast sigmas^2 across the appropriate dimensions
	sigma_sq = reshape(sigmas.^2, 1, 1, length(sigmas))
	total = conj.(dft) .* sigma_sq

	# matrix multiplication along last two dims for each frequency
	result_freq = zeros(ComplexF64, size(dft, 1), size(M, 2), size(M, 2))
	for i in axes(dft, 1)
		result_freq[i, :, :] = total[i, :, :] * permutedims(dft[i, :, :], [2,1])
	end 

	# inverse FFT
	result = irfft(result_freq, 2*T-2, 1)

	return result[1:T, :, :]
end 

function log_likelihood(Y::Matrix{Float64}, Sigma::Array{Float64,3}; sigma_measurement::Union{Vector{Float64}, Nothing}=nothing)
	"""Given second moments, compute log-likelihood of data Y.

        Parameters
        ----------
        Y       : array (Tobs*O)
                    stacked data for O observables over Tobs periods
        Sigma   : array (T*O*O)
                covariance between observables in model for 0, ... , T lags (e.g. from all_covariances)
        sigma_measurement : [optional] array (O)
                            std of measurement error for each observable, assumed zero if not provided

        Returns
        ----------
        L : scalar, log-likelihood
        """
	Tobs, n0 = size(Y)
	
	if sigma_measurement == nothing
		sigma_measurement = zeros(n0)
	end 

	V = build_full_covariance_matrix(Sigma, sigma_measurement, Tobs)
	y = vec(Y) # flatten Y to vector

	return log_likelihood_formula(y, V)
end 

function log_likelihood_formula(y::Vector{Float64}, V::Matrix{Float64})
	"""Implements multivariate normal log-likelihood formula using Cholesky with data vector y and variance V.
        Calculates -log det(V)/2 - y'V^(-1)y/2
    	"""
	# Cholesky factorization
	V_chol = cholesky(V)

	# Quadratic form: y' * V^(-1) * y
	quadratic_form = dot(y, V_chol \ y)

	# Log determinant
	log_determinant = 2 * sum(log.diag(V_chol.L))

	return -(log_determinant + quadratic_form) / 2
end 

"""
Takes in Tx0x0 array Sigma with covariances at each lag t, assembles them into (Tobsx0) x (Tobsx0) matrix of covariances, including measurement errors. 
"""

function build_full_covariance_matrix(Sigma::Array{Float64,3}, sigma_measurement::Vector{Float64}, Tobs::Int)
	"""Takes in T*O*O array Sigma with covariances at each lag t,
    	assembles them into (Tobs*O)*(Tobs*O) matrix of covariances, including measurement errors.
    	"""
	R, O, _ = size(Sigma)
	V = zeros(Tobs, O, Tobs, O)

	for t1 in 1:Tobs
		for t2 in 1::Tobs
			if abs(t1 - t2) >= T
				V[t1, :, t2, :] = zeros(O, O)
			else
				if t1 < t2
					V[t1, :, t2, :] = Sigma[t2 - t1 + 1, :, :]
				elseif t1 > t2
					V[t1, :, t2, :] = transpose(Sigma[t1-t2+1, :, :])
				else 
					measurement_var = diagm(sigma_measurement.^2)
					symmetric_sigma = (Sigma[1, :, :] + transpose(Sigma[1, :, :])) / 2
					V[t1, :, t2, :] = measurement_var + symmetric_sigma
				end 
			end 
		end 
	end 
	return reshape(V, Tobs*O, Tobs*O)
end 
















































