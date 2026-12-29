const GradedBank = ResponseItemBank{<:CumulativeCdf, <:StepPredictor}
const PartialCreditBank = ResponseItemBank{Softmax, <:ComposedPredictor{CumulativeScores, <:StepPredictor}}
const NominalScoreBank = ResponseItemBank{Softmax, <:Union{NominalScores, ComposedPredictor{<:NominalScores}}}
const ProjectedCategoryBank = Union{GradedBank, PartialCreditBank, NominalScoreBank}

# Bound the region where neither endpoint category dominates, on the score
# scale. Then pull both limits through the same curves used by binary banks.
function _category_bounds(bank::GradedBank, i, mass)
    steps = bank.predictor
    ts = _steps(steps).thresholds[i]
    dist = bank.response_function.distribution
    steps, first(ts) + quantile(dist, mass), last(ts) + quantile(dist, 1 - mass)
end

function _category_bounds(bank::PartialCreditBank, i, mass)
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

function _category_bounds(bank::NominalScoreBank, i, mass)
    p = bank.predictor
    scores = p isa NominalScores ? p : p.outer
    ranks = scores.ranks[i]
    lo_rank, hi_rank = extrema(ranks)
    # A constant response has no finite transition region to invert.
    if lo_rank == hi_rank || (p isa ComposedPredictor && p.inner isa LinearProjection &&
            iszero(_item_weight(p.inner.weights, i)))
        return (nothing, -Inf, Inf)
    end
    # The extreme ranks dominate in the tails. A gap of c from every
    # competing rank bounds its total probability by mass, even with ties.
    offsets = ranks .* scores.cut_points[i]
    left = maximum(offsets[k] for k in eachindex(ranks) if ranks[k] == lo_rank)
    right = maximum(offsets[k] for k in eachindex(ranks) if ranks[k] == hi_rank)
    c = log((length(ranks) - 1) * (1 - mass) / mass)
    lo = minimum((left - offsets[k] - c) / (ranks[k] - lo_rank)
        for k in eachindex(ranks) if ranks[k] != lo_rank)
    hi = maximum((offsets[k] - right + c) / (hi_rank - ranks[k])
        for k in eachindex(ranks) if ranks[k] != hi_rank)
    p, lo, hi
end

function item_domain(::OneDimContinuousDomain, ir::ItemResponse{<:ProjectedCategoryBank};
        mass = default_mass)
    p, lo, hi = _category_bounds(ir.item_bank, ir.index, mass)
    if p isa ComposedPredictor
        lo, hi = minmax(_score_boundary(p.inner, ir.index, false, lo),
            _score_boundary(p.inner, ir.index, true, hi))
    end
    IntervalUnion((Interval(lo, hi),))
end

function item_domain(domain::VectorContinuousDomain, ir::ItemResponse{<:ProjectedCategoryBank};
        reference_point = nothing, mass = default_mass)
    p, lo, hi = _category_bounds(ir.item_bank, ir.index, mass)
    p === nothing && return fill(IntervalUnion((Interval(lo, hi),)), domdims(ir.item_bank))
    reference_point === nothing && (reference_point = zeros(domdims(ir.item_bank)))
    left = _score_interval(domain, p.inner, ir.index, false, lo; reference_point)
    right = _score_interval(domain, p.inner, ir.index, true, hi; reference_point)
    [complement(union(l, r)) for (l, r) in zip(left, right)]
end
