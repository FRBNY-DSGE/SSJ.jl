using LinearAlgebra, LinearAlgebra.LAPACK

"""Ensure 'x' is returned as a tuple"""
function make_tuple(x)
    return isa(x, Union{Tuple, Array}) ? x : (x,)
end

"""Center 'x' by subtracting its mean, returning deviations from average"""
function demean(x)
    return x .- sum(x)/length(x)
end

"""Compute the LU factorization of a matrix"""
function factor(X)
    return factorize(X)
end

"""Solve the linear system 'Z * sol = y' using a precomputed factorization"""
function factored_solve(Z, y)
    return Z \ y
end

"""Remove a trailing '_p' from string 's' if present"""
function unprime(s)
    if (s[end-1:end] == "_p")
        return s[1:end-2]
    else
        return s
    end
end

"""Lowercase the first character of string 's'"""
function uncapitalize(s)
    return lowercasefirst(s)
end

"""Compute elements of 'l1' that are not in 'l2'"""
function list_diff(l1, l2)
   return setdiff(l1, l2)
end

"""Form a dictionary containing key-value pairs from 'd1' whose keys are not in 'd2'"""
function dict_diff(d1, d2)
    dict = Dict()
    for k in setdiff(keys(d1), keys(d2))
        dict[k] = d1[k]
    end
    return dict
end

"""Convert 'data' into a Set. If 'data' is a string, wrap it in a one-element Set"""
function smart_set(data)
    if (isa(data, AbstractString))
        return Set([data])
    else
        return Set(data)
    end
end

"""Pair 'keys' with 'values' in a zip. If 'values' is a scalar Float64, wrap it in a one-element array"""
function smart_zip(keys, values)
    if isa(values, Float64)
        return zip(keys, [values])
    else
        return zip(keys, values)
    end
end

"""Create a zero-filled container of length 'n'. Returns a scalar 0.0 if 'n == 1'"""
function smart_zeros(n)
    if n > 1
        return zeros(n)
    else
        return 0.0
    end
end

"""Compute the logit (softmax) probabilities of rows of 'V'"""
function logit(V, scale)
    Vmax = maximum(V, dims=1)
    Vnorm = V .- Vmax
    Vexp = exp.(Vnorm / scale)
    P = Vexp ./ sum(Vexp, dims=1)
    return P
end

"""Compute the log-sum-exp across rows of 'V', giving the log of the denominator of the softmax"""
function logsum(V, scale)
    Vmax = maximum(V, dims=1)
    Vnorm = V .- Vmax  #normalises V
    Vexp = exp.(Vnorm / scale)
    Vsum = sum(Vexp, dims=1)
    EV = Vmax + scale .* log.(Vsum)
    return EV
end

"""Compute both the softmax probabilities and the expectation values"""
function logit_choice(V, scale)
    P = logit(V, scale)
    EV = logsum(V, scale)
    return P, EV
end

"""Generated function to detect indices of nonconcave segments in a value function"""
@generated function nonconcave(Va, ilower, iupper)

    nA = size(Va)
    vmin = Inf
    vmax = -Inf

    # find vmin & vmax
    for ia in 1:(nA-1)
        if Va[ia+1] > Va[ia]
            vmin_temp = Va[ia]
            vmax_temp = Va[ia+1]
            if vmin_temp < vmin
                vmin = vmin_temp
            end
            if vmax_temp > vmax
                vmax = vmax_temp
            end
        end
    end

    # Find ilower
    if vmax == -Inf
        ilower_ = nA
    else
        ia = nA
        while ia > 0
            if Va[ia] > vmax
                break
            end
            ia -= 1
        end
        ilower_ = ia
    end

    # Find iupper
    if vmin == Inf
        iupper_ = 0
    else
        ia = 0
        while ia < nA
            if Va[ia] < vmin
                break
            end
            ia += 1
        end
        iupper_ = ia
    end
end
