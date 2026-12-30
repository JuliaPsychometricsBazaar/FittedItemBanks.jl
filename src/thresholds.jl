"""
    Thresholds(thresholds)

Subtract the step thresholds for item `i` from its scalar score `z`, returning
`z .- thresholds[i]`. Supply a vector of vectors, one matrix column per item,
or a single vector for one item. Thresholds are on the score scale.
[`CumulativeCdf`](@ref) requires ordered thresholds. Partial credit allows
unordered steps.
"""
struct Thresholds{T <: AbstractVector{<:AbstractVector{<:Real}}}
    thresholds::T

    function Thresholds(ts::T) where {T <: AbstractVector{<:AbstractVector{<:Real}}}
        for t in ts
            isempty(t) && throw(ArgumentError("each item requires at least one threshold"))
            all(isfinite, t) || throw(ArgumentError("thresholds must be finite"))
        end
        new{T}(ts)
    end
end

Thresholds(ts::AbstractMatrix{<:Real}) = Thresholds(eachcol(ts))
Thresholds(t::AbstractVector{<:Real}) = Thresholds([t])

Base.length(p::Thresholds) = length(p.thresholds)
DomainType(::Thresholds) = OneDimContinuousDomain()
domdims(::Thresholds) = 0
ScoreType(::Thresholds) = VectorScore()
num_scores(p::Thresholds, i) = length(p.thresholds[i])
item_params(p::Thresholds, i) = (; thresholds = p.thresholds[i])
(p::Thresholds)(i, z) = z .- p.thresholds[i]

function _prepare_predictor(p::Thresholds, i)
    t = p.thresholds[i]
    z -> z .- t
end

subset(p::Thresholds, idxs) = Thresholds(copy.(p.thresholds[idxs]))
subset_view(p::Thresholds, idxs) = Thresholds(@view p.thresholds[idxs])
convert_parameter_type(T::Type, p::Thresholds) = Thresholds([T.(t) for t in p.thresholds])

const StepPredictor = Union{Thresholds, ComposedPredictor{<:Thresholds}}
_steps(p::Thresholds) = p
_steps(p::ComposedPredictor{<:Thresholds}) = p.outer

_linear_steps(thresholds, discriminations) =
    ComposedPredictor(Thresholds(thresholds), LinearProjection(discriminations))

"""
    GRMItemBank(steps; distribution = std_logistic)
    GRMItemBank(; thresholds, discriminations, distribution = std_logistic)

Build a graded response model with strictly increasing thresholds per item.
The first form is shorthand for `ResponseItemBank(CumulativeCdf(distribution), steps)`.
The keyword form subtracts score-scale thresholds after projecting the ability
with [`LinearProjection`](@ref). See also [`GPCMItemBank`](@ref).
"""
GRMItemBank(steps::StepPredictor; distribution = std_logistic) =
    ResponseItemBank(CumulativeCdf(distribution), steps)

GRMItemBank(; thresholds, discriminations, distribution = std_logistic) =
    GRMItemBank(_linear_steps(thresholds, discriminations); distribution)

function _validate_response(::CumulativeCdf, p)
    p isa StepPredictor || throw(ArgumentError("CumulativeCdf requires a Thresholds predictor"))
    for (i, ts) in pairs(_steps(p).thresholds)
        all(k -> ts[k] < ts[k + 1], 1:(length(ts) - 1)) ||
            throw(ArgumentError("thresholds for item $i must be strictly increasing"))
    end
end

"""
    CumulativeScores()

Convert adjacent log odds `s` into category logits `[0; cumsum(s)]`.
Compose this transformation with a step predictor and use [`Softmax`](@ref)
to obtain a generalized partial credit model.
"""
struct CumulativeScores end

function _check_composition(::CumulativeScores, inner)
    ScoreType(inner) isa VectorScore ||
        throw(ArgumentError("CumulativeScores requires a vector of step scores"))
end

ScoreType(::CumulativeScores) = VectorScore()
num_scores(p::ComposedPredictor{CumulativeScores}, i) = num_scores(p.inner, i) + 1
(::CumulativeScores)(i, scores) = vcat(zero(eltype(scores)), cumsum(scores))
item_params(p::ComposedPredictor{CumulativeScores}, i) = item_params(p.inner, i)
subset(p::CumulativeScores, idxs) = p
subset_view(p::CumulativeScores, idxs) = p
convert_parameter_type(::Type, p::CumulativeScores) = p

"""
    GPCMItemBank(steps)
    GPCMItemBank(; thresholds, discriminations)

Build the generalized partial credit model from a [`Thresholds`](@ref)
predictor, optionally composed with a scalar score. This is shorthand for
`ResponseItemBank(Softmax(), ComposedPredictor(CumulativeScores(), steps))`.
The keyword form uses the same score-scale thresholds and linear projection
as [`GRMItemBank`](@ref), allowing the steps to occur in any order.

### References:

 * [*A Generalized Partial Credit Model: Application of an EM Algorithm*,
    Muraki, E., (1992).
    Applied Psychological Measurement.
   ](https://doi.org/10.1177/014662169201600206)
 * [*A Generalized Partial Credit Model*,
    Muraki, E. (1997).
    In Handbook of Modern Item Response Theory.
   ](https://doi.org/10.1007/978-1-4757-2691-6_9)
"""
GPCMItemBank(steps::StepPredictor) =
    ResponseItemBank(Softmax(), ComposedPredictor(CumulativeScores(), steps))

GPCMItemBank(; thresholds, discriminations) =
    GPCMItemBank(_linear_steps(thresholds, discriminations))
