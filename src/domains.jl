# A response function bounds its transition on a scalar score. The first
# result is the predictor leading to that score (nothing for direct input).
function _score_bounds(r::BinaryCdf, p, i, mass)
    p, quantile(r.distribution, mass), cquantile(r.distribution, mass)
end

# A missing transition denotes a constant response. Keep it distinct from
# an unbounded interval so it can be skipped when combining active items.
function _transition_domain(ir::ItemResponse{<:ResponseItemBank}, mass)
    bank, i = ir.item_bank, ir.index
    bounds = _score_bounds(bank.response_function, bank.predictor, i, mass)
    bounds === nothing && return nothing
    p, lo, hi = bounds
    _preimage(p, i, lo, hi)
end

_preimage(::Nothing, i, lo, hi) = (lo, hi)
_preimage(p, i, lo, hi) = (_inverse_score(p, i, lo), _inverse_score(p, i, hi))

function _preimage(p::Union{LinearPredictor, LinearProjection}, i, lo, hi)
    a = _item_weight(_weights(p), i)
    iszero(a) && return nothing
    _inverse_score(p, i, lo), _inverse_score(p, i, hi)
end

function _preimage(p::BSplinePredictor, i, lo, hi)
    k = knots(p.bases[i])
    first(k), last(k)
end

function _preimage(p::ComposedPredictor, i, lo, hi)
    bounds = _preimage(p.outer, i, lo, hi)
    bounds === nothing && return nothing
    _preimage(p.inner, i, bounds...)
end

_domain_interval(::Nothing) = IntervalUnion((Interval(-Inf, Inf),))
_domain_interval(bounds) = IntervalUnion((Interval(minmax(bounds...)...),))

function item_domain(::OneDimContinuousDomain, ir::ItemResponse{<:ResponseItemBank};
        mass = default_mass)
    _domain_interval(_transition_domain(ir, mass))
end
