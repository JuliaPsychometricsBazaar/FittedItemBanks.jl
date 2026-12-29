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

const GradedBank = ResponseItemBank{<:CumulativeCdf, <:StepPredictor}
const PartialCreditBank = ResponseItemBank{Softmax, <:ComposedPredictor{CumulativeScores, <:StepPredictor}}
const ThresholdBank = Union{GradedBank, PartialCreditBank}

# Bound the region where neither endpoint category dominates, on the score
# scale. Then pull both limits through the same curves used by binary banks.
function _step_bounds(bank::GradedBank, i, mass)
    steps = bank.predictor
    ts = _steps(steps).thresholds[i]
    dist = bank.response_function.distribution
    steps, first(ts) + quantile(dist, mass), last(ts) + quantile(dist, 1 - mass)
end

function _step_bounds(bank::PartialCreditBank, i, mass)
    steps = bank.predictor.inner
    ts = _steps(steps).thresholds[i]
    # Require the endpoint logit to exceed every competitor by at least c.
    # A competitor k steps away differs by k*z minus a prefix or suffix sum.
    c = log(length(ts) * (1 - mass) / mass)
    lo, hi = Inf, -Inf
    prefix = suffix = zero(eltype(ts))
    for k in eachindex(ts)
        prefix += ts[k]
        suffix += ts[end - k + 1]
        lo = min(lo, (prefix - c) / k)
        hi = max(hi, (suffix + c) / k)
    end
    steps, lo, hi
end

function item_domain(::OneDimContinuousDomain, ir::ItemResponse{<:ThresholdBank};
        mass = default_mass)
    steps, lo, hi = _step_bounds(ir.item_bank, ir.index, mass)
    if steps isa ComposedPredictor
        lo, hi = minmax(_score_boundary(steps.inner, ir.index, false, lo),
            _score_boundary(steps.inner, ir.index, true, hi))
    end
    IntervalUnion((Interval(lo, hi),))
end

function item_domain(domain::VectorContinuousDomain, ir::ItemResponse{<:ThresholdBank};
        reference_point = nothing, mass = default_mass)
    steps, lo, hi = _step_bounds(ir.item_bank, ir.index, mass)
    reference_point === nothing && (reference_point = zeros(domdims(ir.item_bank)))
    left = _score_interval(domain, steps.inner, ir.index, false, lo; reference_point)
    right = _score_interval(domain, steps.inner, ir.index, true, hi; reference_point)
    [complement(union(l, r)) for (l, r) in zip(left, right)]
end
