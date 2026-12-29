function bsplines_unchecked(basis::BSplineBasis, leftknot, x,
        drv = NoDerivative(); derivspace = nothing)
    dest = bsplines_destarray(basis, x, drv, derivspace)
    offset = @inbounds _bsplines!(dest, derivspace, basis, x, leftknot, drv)
    bsplines_offsetarray(dest, offset, drv)
end

function bsplines_flat_extrap(basis, x)
    k = knots(basis)
    return bsplines(basis, clamp(x, k[1], k[end]))
end

function bsplines_cubic_extrap(basis, x)
    k = knots(basis)
    leftknot = intervalindex(basis, clamp(x, k[1], k[end]))
    return bsplines_unchecked(basis, leftknot, x)
end

"""
    BSplinePredictor(bases, params)

Evaluate one B-spline per item, with `params[i]` containing a coefficient
for every basis function in `bases[i]`. Outside the knots the first or last
polynomial piece continues. The ability range uses the outer knots, since
a spline need not be monotone.
"""
struct BSplinePredictor{B <: AbstractVector, P <: AbstractVector}
    bases::B
    params::P

    function BSplinePredictor(bases::B, params::P) where {
            B <: AbstractVector, P <: AbstractVector}
        length(bases) == length(params) ||
            throw(DimensionMismatch("expected one coefficient vector per spline basis"))
        for i in eachindex(bases, params)
            length(bases[i]) == length(params[i]) ||
                throw(DimensionMismatch("expected one coefficient per basis function for item $i"))
        end
        new{B, P}(bases, params)
    end
end

Base.length(p::BSplinePredictor) = length(p.bases)
DomainType(::BSplinePredictor) = OneDimContinuousDomain()
domdims(::BSplinePredictor) = 0

item_params(p::BSplinePredictor, i) = (; basis = p.bases[i], params = p.params[i])

function _prepare_predictor(p::BSplinePredictor, i)
    basis, params = p.bases[i], p.params[i]
    θ -> begin
        # BSplines returns only the active basis functions, with their original indices.
        values = bsplines_cubic_extrap(basis, θ)
        sum(j -> values[j] * params[j], eachindex(values))
    end
end

(p::BSplinePredictor)(i, θ) = _prepare_predictor(p, i)(θ)

function _score_boundary(p::BSplinePredictor, i, outcome, z)
    k = knots(p.bases[i])
    outcome ? last(k) : first(k)
end

function subset(p::BSplinePredictor, idxs)
    BSplinePredictor(p.bases[idxs], copy.(p.params[idxs]))
end

@views function subset_view(p::BSplinePredictor, idxs)
    BSplinePredictor(p.bases[idxs], p.params[idxs])
end

function convert_parameter_type(T::Type, p::BSplinePredictor)
    bases = [BSplineBasis(order(b), T.(breakpoints(b))) for b in p.bases]
    BSplinePredictor(bases, [T.(v) for v in p.params])
end

"""
    BSplineItemBank(bases, params)

Logistic [`CdfItemBank`](@ref) with a [`BSplinePredictor`](@ref).
"""
const BSplineItemBank = CdfItemBank{<:Logistic, <:BSplinePredictor}
BSplineItemBank(bases, params) = CdfItemBank(std_logistic, BSplinePredictor(bases, params))
