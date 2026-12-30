const GradedBank = ResponseItemBank{<:CumulativeCdf, <:StepPredictor}
const PartialCreditBank = ResponseItemBank{Softmax, <:ComposedPredictor{CumulativeScores, <:StepPredictor}}
const NominalScoreBank = ResponseItemBank{Softmax, <:NominalScorePredictor}
const ProjectedCategoryBank = Union{GradedBank, PartialCreditBank, NominalScoreBank}

_category_inner(p::Union{Thresholds, NominalScores}) = nothing
_category_inner(p::ComposedPredictor) = p.inner

# Each of n competitors contributes at most mass / (n * (1 - mass))
# relative to the dominant category. Work in log space for small tolerances.
_logit_gap(n, mass) = log(n) + log1p(-mass) - log(mass)

# Bound the region where neither endpoint category dominates, on the score
# scale. Then pull both limits through the same curves used by binary banks.
function _score_bounds(r::CumulativeCdf, steps::StepPredictor, i, mass)
    ts = _steps(steps).thresholds[i]
    dist = r.distribution
    _category_inner(steps), first(ts) + quantile(dist, mass), last(ts) + cquantile(dist, mass)
end

function _score_bounds(::Softmax, p::ComposedPredictor{CumulativeScores, <:StepPredictor},
        i, mass)
    steps = p.inner
    ts = _steps(steps).thresholds[i]
    # Require the endpoint logit to exceed every competitor by at least c.
    # A competitor k steps away differs by k*z minus a prefix or suffix sum.
    c = _logit_gap(length(ts), mass)
    lo, hi = Inf, -Inf
    prefix = suffix = zero(eltype(ts))
    for k in eachindex(ts)
        prefix += ts[k]
        suffix += ts[end - k + 1]
        lo = min(lo, (prefix - c) / k)
        hi = max(hi, (suffix + c) / k)
    end
    _category_inner(steps), lo, hi
end

function _score_bounds(::Softmax, p::NominalScorePredictor, i, mass)
    scores = p isa NominalScores ? p : p.outer
    ranks = scores.ranks[i]
    lo_rank, hi_rank = extrema(ranks)
    # A constant response has no finite transition region to invert.
    lo_rank == hi_rank && return nothing
    # The extreme ranks dominate in the tails. A gap of c from every
    # competing rank bounds its total probability by mass, even with ties.
    offsets = ranks .* scores.cut_points[i]
    left = maximum(offsets[k] for k in eachindex(ranks) if ranks[k] == lo_rank)
    right = maximum(offsets[k] for k in eachindex(ranks) if ranks[k] == hi_rank)
    c = _logit_gap(length(ranks) - 1, mass)
    lo = minimum((left - offsets[k] - c) / (ranks[k] - lo_rank)
        for k in eachindex(ranks) if ranks[k] != lo_rank)
    hi = maximum((offsets[k] - right + c) / (hi_rank - ranks[k])
        for k in eachindex(ranks) if ranks[k] != hi_rank)
    _category_inner(p), lo, hi
end

function item_domain(domain::VectorContinuousDomain, ir::ItemResponse{<:ProjectedCategoryBank};
        reference_point = nothing, mass = default_mass)
    bounds = _score_bounds(ir.item_bank.response_function, ir.item_bank.predictor, ir.index, mass)
    bounds === nothing && return fill(_domain_interval(nothing), domdims(ir.item_bank))
    p, lo, hi = bounds
    reference_point === nothing && (reference_point = zeros(domdims(ir.item_bank)))
    left = _score_interval(domain, p, ir.index, false, lo; reference_point)
    right = _score_interval(domain, p, ir.index, true, hi; reference_point)
    [complement(union(l, r)) for (l, r) in zip(left, right)]
end
