using LinearAlgebra: dot

function _check_item_count(offsets, weights)
    length(offsets) == size(weights, ndims(weights)) ||
        throw(DimensionMismatch("expected one coefficient or column per item"))
end

"""
    DifficultyDiscrimination(difficulties, discriminations)

Predict `(θ - b) * a` for scalar abilities or `dot(θ .- b, a)` for vector
abilities. Each item has a scalar difficulty `b`. Supply discriminations as
a vector for scalar abilities or a matrix with one column per item for MIRT.
Call `predictor(i, θ)` to evaluate item `i` before applying a CDF.
"""
struct DifficultyDiscrimination{B <: AbstractVector{<:Number}, A <: AbstractVecOrMat{<:Number}}
    difficulties::B
    discriminations::A

    function DifficultyDiscrimination(b::B, a::A) where {
            B <: AbstractVector{<:Number}, A <: AbstractVecOrMat{<:Number}}
        _check_item_count(b, a)
        new{B, A}(b, a)
    end
end

"""
    SlopeIntercept(intercepts, slopes)

Predict `θ * a - d` for scalar abilities or `dot(θ, a) - d` for vector
abilities. The intercept `d` is **subtracted**. Supply slopes as a vector
for scalar abilities or a matrix with one column per item for MIRT.
Use `convert(SlopeIntercept, p)` to convert a [`DifficultyDiscrimination`](@ref)
predictor, or [`reparameterize`](@ref) to transform an entire bank.
"""
struct SlopeIntercept{D <: AbstractVector{<:Number}, A <: AbstractVecOrMat{<:Number}}
    intercepts::D
    slopes::A

    function SlopeIntercept(d::D, a::A) where {
            D <: AbstractVector{<:Number}, A <: AbstractVecOrMat{<:Number}}
        _check_item_count(d, a)
        new{D, A}(d, a)
    end
end

const LinearPredictor = Union{DifficultyDiscrimination, SlopeIntercept}

_weights(p::DifficultyDiscrimination) = p.discriminations
_weights(p::SlopeIntercept) = p.slopes
_item_weight(a::AbstractVector, i) = a[i]
_item_weight(a::AbstractMatrix, i) = @view a[:, i]

Base.length(p::DifficultyDiscrimination) = length(p.difficulties)
Base.length(p::SlopeIntercept) = length(p.intercepts)
DomainType(p::LinearPredictor) = _weights(p) isa AbstractVector ?
    OneDimContinuousDomain() : VectorContinuousDomain()
domdims(p::LinearPredictor) = _weights(p) isa AbstractVector ? 0 : size(_weights(p), 1)

function item_params(p::DifficultyDiscrimination, i)
    (; difficulty = p.difficulties[i], discrimination = _item_weight(p.discriminations, i))
end

function item_params(p::SlopeIntercept, i)
    (; intercept = p.intercepts[i], slope = _item_weight(p.slopes, i))
end

# Capture an item's parameters once for repeated evaluation over an ability grid.
_prepare_predictor(p, i) = θ -> p(i, θ)

function _prepare_predictor(p::DifficultyDiscrimination, i)
    (; difficulty, discrimination) = item_params(p, i)
    θ -> _centered_score(θ, difficulty, discrimination)
end

_centered_score(θ, b, a::Number) = (θ - b) * a
_centered_score(θ, b, a::AbstractVector) = dot(θ .- b, a)

function _prepare_predictor(p::SlopeIntercept, i)
    (; intercept, slope) = item_params(p, i)
    θ -> _projection(θ, slope) - intercept
end

_projection(θ, a::Number) = θ * a
_projection(θ, a::AbstractVector) = dot(θ, a)

(p::LinearPredictor)(i, θ) = _prepare_predictor(p, i)(θ)

function _inverse_score(p::DifficultyDiscrimination, i, z)
    z / p.discriminations[i] + p.difficulties[i]
end
function _inverse_score(p::SlopeIntercept, i, z)
    (z + p.intercepts[i]) / p.slopes[i]
end

# In MIRT the scalar difficulty shifts every coordinate of θ.
_weight_sums(a::AbstractVector) = a
_weight_sums(a::AbstractMatrix) = vec(sum(a; dims = 1))

function Base.convert(::Type{SlopeIntercept}, p::DifficultyDiscrimination)
    SlopeIntercept(p.difficulties .* _weight_sums(p.discriminations), p.discriminations)
end

function Base.convert(::Type{DifficultyDiscrimination}, p::SlopeIntercept)
    sums = _weight_sums(p.slopes)
    i = findfirst(iszero, sums)
    if i !== nothing
        reason = iszero(p.intercepts[i]) ? "difficulty is not identifiable" :
                 "no difficulty can reproduce the intercept"
        throw(DomainError(sums[i], "item $i has zero slope sum, so $reason"))
    end
    DifficultyDiscrimination(p.intercepts ./ sums, p.slopes)
end

_map_parameters(f, p::DifficultyDiscrimination) =
    DifficultyDiscrimination(f(p.difficulties), f(p.discriminations))
_map_parameters(f, p::SlopeIntercept) = SlopeIntercept(f(p.intercepts), f(p.slopes))

subset(p::LinearPredictor, idxs) = _map_parameters(a -> copy(selectdim(a, ndims(a), idxs)), p)
subset_view(p::LinearPredictor, idxs) = _map_parameters(a -> selectdim(a, ndims(a), idxs), p)
convert_parameter_type(T::Type, p::LinearPredictor) =
    _map_parameters(a -> convert(AbstractArray{T}, a), p)

# Convert the distribution quantile to a boundary in the predictor's input.
_score_boundary(p, i, outcome, z) = _inverse_score(p, i, z)

function _score_interval(::OneDimContinuousDomain, p, i, outcome, z)
    t = _score_boundary(p, i, outcome, z)
    outcome ? (t..Inf) : (-Inf..t)
end

_projection_boundary(p, i, outcome, z) = (p, z)

function _score_interval(::VectorContinuousDomain, p, i, outcome, z; reference_point)
    p, z = _projection_boundary(p, i, outcome, z)
    a = _item_weight(_weights(p), i)
    c0 = p(i, reference_point)
    acc = Vector{IntervalUnion}(undef, length(a))
    for (d, a_d) in pairs(a)
        if a_d != 0
            t = (z - c0) / a_d
            if outcome == (a_d > 0)
                acc[d] = IntervalUnion((Interval(t, Inf),))
            else
                acc[d] = IntervalUnion((Interval(-Inf, t),))
            end
        elseif outcome ? c0 >= z : c0 <= z
            acc[d] = IntervalUnion((Interval(-Inf, Inf),))
        else
            acc[d] = IntervalUnion(())
        end
    end
    return acc
end
