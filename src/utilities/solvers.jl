""" Simple nonlinear solvers """
using LinearAlgebra
using Printf

"""Simple line search solver for root x satisfying f(x)=0 using Newton direction.

    Backtracks if input invalid or improvement is not at least half the predicted improvement.

    Parameters
    ----------
    f               : function, to solve for f(x)=0, input and output are arrays of same length
    x0              : array (n), initial guess for x
    y0              : [optional] array (n), y0=f(x0), if already known
    tol             : [optional] scalar, solver exits successfully when |f(x)| < tol
    maxcount        : [optional] int, maximum number of Newton steps
    backtrack_c     : [optional] scalar, fraction to backtrack if step unsuccessful, i.e.
                        if we tried step from x to x+dx, now try x+backtrack_c*dx

    Returns
    ----------
    x       : array (n), (approximate) root of f(x)=0
    y       : array (n), y=f(x), satisfies |y| < tol (orig code comment in solvers.py file)
    """
function newton_solvers(f, x0, y0=nothing, tol=1e-9, maxcount=100, backtrack_c=0.5, verbose=true)

    x = x0
    y = y0
    if y === nothing
        y = f(x)
    end

    for count in 1:maxcount
        if verbose
            printit(count, x, y)
        end

        if maximum(abs(y)) < tol
            return x, y
        end

        J = obtain_J(f, x, y)
        dx = J \ -y

        # backtrack at most 29 times
        for bcount in 1:30
            try
                ynew = f(x + dx)
            catch e
                if isa(e, ArgumentError)
                    if verbose
                        println("Backtracking\n")
                    end
                    dx *= backtrack_c
                else
                    rethrow(e)
                end
            else
                predicted_improvement = -sum((J * dx) .* y) * ((1 - 1 / 2^bcount) + 1) /2
                actual_improvement = (sum(y.^2) - sum(ynew.^2)) / 2
                if actual_improvement < predicted_improvement / 2
                    if verbose
                        println("Backtracking\n")
                    end
                    dx *x = backtrack_c
                else
                    y = ynew
                    x += dx
                    break
                end
            end
        end
    end
end

"""Similar to newton_solver, but solves f(x)=0 using approximate rather than exact Newton direction,
    obtaining approximate Jacobian J=f'(x) from Broyden updating (starting from exact Newton at f'(x0)).

    Backtracks only if error raised by evaluation of f, since improvement criterion no longer guaranteed
    to work for any amount of backtracking if Jacobian not exact.
    """
function broyden_solver(f, x0, y0=nothing, tol=1e-9, maxcount=100, backtrack_c=0.5, verbose=true)

    x = x0
    y = y0

    if y == nothing
        y = f(x)
    end

    for count in 1:maxcount
        if verbose
            @printf "Iteration: %d, x: %s, y: %s\n" count string(x) string(y)
        end

        if maximum(abs(y)) < tol
            return x, y
        end

        # initialize J with Newton
        if count == 1
            J = obtain_j(f,x,y)
        end

        if length(x) == length(y)
            dx = J \ -y
        elseif length(x) < length(y)
            @warn "Dimension of x, $(length(x)) is less than dimension of y, $(length(y)). Using least-squares criterion to solve for approximate root."
            dx = ldiv(J, -y)
        else
            throw(ErrorException("Dimensions of x, $(length(x)) is greater than dimension of y, $(length(y)). Cannot solve underdetermined system.")
        end

        # backtrack at most 29 times
        for bcount in 1:29
            try
                ynew = f(x + dx)
            catch e
                if isa(e, ArgumentError)
                    if verbose
                        println("Backtracking\n")
                    end
                    dx *= backtrack_c
                else
                    rethrow(e)
                end
            else
                J = broyden_update(J, dx, ynew - y)
                y = ynew
                x += dx
                break
            end
        end
        else
            throw(ErrorException("Too many backtracks, maybe bad initial guess"))
        end
    end
    else
        throw(ErrorException("No convergence after $maxcount iterations"))
    end
end

""" Finds Jacobian f'(x) around y=f(x)"""
function obtain_J(f, x, y, h=1e-5)
    nx = length(x)
    ny = length(y)
    J = Matrix{Float64}(undef, ny, nx)

    for i in 1:nx
        dx = zeros(length(x))
        dx[i] = h
        J[:,i] = (f(x .+ dx) .- y) / h
    end

    return J
end

""" Returns Broyden update to approximate Jacobian J, given that last change in inputs to function was dx and led to ouput change of dy"""
function broyden_update(J, dx, dy)
    return J + ((dy - J * dx) / norm(dx)^2) * dx
end

""" Convenience printing function for verbose iterations. """
function printit(it, x, y, kwargs)
    println("On iteration $it")
    println("x = " * join(map(xi -> @sprintf("%,3f", xi), x), ","))
    println("y = " * join(map(yi -> @sprintf("%.3f", yi), y), ","))

    for (kw, val) in kwargs
        println("$kw = " * @sprintf("%.3f", val))
    end
    println()
end
