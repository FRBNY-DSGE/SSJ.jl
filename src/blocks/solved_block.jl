""" A 'SolvedBlock' represents a block where some outputs (targets) are solved for a given set of unknowns
and a nested 'block'. 

This is a parent block that wraps an inner block, solving a system of equations that maps 'unknowns' to 'targets'
 using a numerical solver. 

Need to provide the list of blocks comprising the model, list of unknowns, and list of targets. 
Using jac asks for the Jacobian of a SolvedBlock, looking for the 'G' matrices of the smaller models, which then become the 'curlyJ' Jacobians of the block. 

Using td to evaluate a SolvedBlock on a path solves for the nonlinear transition path such that all internal 
targets of the small model are zero. 
"""

struct SolvedBlock <: ParentBlock
    M
    steady_state_options
    solve_steady_state_options
    impulse_nonlinear_options
    solve_impulse_nonlinear_options
    impulse_linear_options
    jacobian_options
    partial_jacobians_options

    # Inner blocks that are being wrapped
    block
    name
    unknowns
    targets
    solver
    solver_kwargs
    
    # inputs and outputs required after unknowns are endogenized
    inputs
    outputs
    
    kids # direct children of this block in the DAG
    descendants # all downstream children 


    function SolvedBlock(block, name, unknowns, targets; solver=nothing, solver_kwargs=Dict())
        _M = Bijection(Dict())
        _steady_state_options = Dict()
        _solve_steady_state_options = Dict{String, Any}(
            "solver" => "",
            "solver_kwargs" => Dict(),
            "ttol" => 1e-12,
            "ctol" => 1e-9,
            "verbose" => false,
            "constrained_method" => "linear_continuation",
            "constrained_kwargs" => Dict())
        _impulse_nonlinear_options = Dict()
        _solve_impulse_nonlinear_options = Dict(
            "tol" => 1e-8,
            "maxit" => 30,
            "verbose" => true)
        _impulse_linear_options = Dict()
        _jacobian_options = Dict()
        _partial_jacobians_options = Dict()

	# set block properties
        _block = block
        _name = (name[1]=='_') ? name[2:end] : name
        _unknowns = unknowns
        _targets = targets
        _solver = solver
        _solver_kwargs = solver_kwargs

        _name, _kids, _descendants = construct_parent([block]; name=_name)

        if length(unknowns) ≠ length(targets)
            error("Unknowns and targets different sizes in SolvedBlock")
        elseif Set(keys(unknowns)) ⊈  block.inputs
            error("Unknowns has element $(setdiff(OrderedSet(keys(unknowns)), block.inputs)) not in inputs in SolvedBlock")
        elseif Set(targets) ⊈ block.outputs
            error("target has element $(setdiff(OrderedSet(targets), block.outputs)) not in outputs in SolvedBlock")
        end
        
	# remove unknowns from inputs and treat them as endogenous
        _outputs = block.outputs ∪ Set(keys(_unknowns))
        _inputs = setdiff(block.inputs, Set(keys(_unknowns)))
        
        new(_M,
            _steady_state_options,
            _solve_steady_state_options,
            _impulse_nonlinear_options,
            _solve_impulse_nonlinear_options,
            _impulse_linear_options,
            _jacobian_options,
            _partial_jacobians_options,
            _block,
            _name,
            _unknowns,
            _targets,
            _solver,
            _solver_kwargs,
            _inputs,
            _outputs,
            _kids,
            _descendants
            )
    end
end

function solved(f, unknowns, targets; solver=nothing, solver_kwargs=Dict(), name="")
    return SolvedBlock(rename(simple(f); name=String(nameof(f))*"_inner"), String(nameof(f)), unknowns, targets; solver=solver, solver_kwargs=solver_kwargs)
end

Base.show(io::IO, sb::SolvedBlock) = print(io, "<SolvedBlock '$(sb.name)'>")

""" Computes the steady state for a 'SolvedBlock'. If block name is in 'dissolve', uses 'solve' method;
otherwise uses its own solver.
"""
function _steady_state(sb::SolvedBlock, calibration; dissolve, options, kwargs...)
    if sb.name ∈ dissolve
        kwargs[:solver] = "solved"
        unknowns = Dict(k => v for (k, v) in calibration if k ∈ keys(sb.unknowns))
    else
        unknowns = sb.unknowns
        if :solver ∉ keys(kwargs)
            isempty(kwargs) && (kwargs = Dict())
            kwargs[:solver] = sb.solver
        end
    end

    return solve_steady_state(sb.block, calibration, unknowns, sb.targets; options=options, kwargs...)
end

""" Solves for nonlinear impulse responses for a 'SolvedBlock'.

Uses internal Jacobians and optionally a factored H_U Jacobian from 'Js'. 
"""
function _impulse_nonlinear(sb::SolvedBlock, ss, inputs; outputs, internals, Js, options, ss_initial, kwargs...)
    return solve_impulse_nonlinear(sb.block, OrderedSet(sb.unknowns), OrderedSet(sb.targets), inputs; outputs=outputs, internals=internals, Js=Js, options=options, H_U_factored=_get_H_U_factored(sb, Js), ss_initial=ss_initial, kwargs...)
end

#implement later
function _impulse_linear(sb::SolvedBlock, ss, inputs, outputs, js, options)
end

""" Computes the Jacobian for a 'SolvedBlock' via solving the inner block. 
Returns only the requested output sub-block from the full Jacobian.
"""
function _jacobian(sb::SolvedBlock, ss, inputs, outputs; T, Js, options)
    return solve_jacobian(sb.block, ss, OrderedSet(keys(sb.unknowns)), OrderedSet(sb.targets), inputs, outputs; T=T, Js=Js, options=options, H_U_factored=_get_H_U_factored(sb, Js))[outputs]
end

""" Computes partial Jacobians and the factored H_U Jacobian for internal use. 
Returns a merged dictionary of all partial Jacobians, including factored H_U. 
"""
function _partial_jacobians(sb::SolvedBlock, ss, inputs, outputs; T, Js, options)
    inner_Js = partial_jacobians(sb.block, ss, OrderedSet(keys(sb.unknowns)) ∪ inputs, OrderedSet(sb.targets) ∪ setdiff(outputs, keys(sb.unknowns)); T=T, Js=Js, options=options)
    H_U = jacobian(sb.block, ss, OrderedSet(keys(sb.unknowns)), OrderedSet(sb.targets); T=T, Js=inner_Js, options=options)
    H_U_factored = FactoredJacobianDict(H_U; T=T)
    return merge(inner_Js, Dict(sb.name => H_U_factored))
end

function _get_H_U_factored(sb::SolvedBlock, Js)
    if sb.name ∈ keys(Js) && isa(Js[sb.name], FactoredJacobianDict)
        return Js[sb.name]
    else
        return nothing
    end
end
