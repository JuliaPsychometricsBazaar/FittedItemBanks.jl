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

# The transition is a slab between two values of dot(direction, θ).
# Keep endpoints in score order, even when an outer curve reverses them.
struct ProjectedDomain{V <: AbstractVector, L <: Real, R <: Real}
    direction::V
    left::L
    right::R
end

# Write each affine predictor as dot(a, θ) - shift.
_projection_shift(::LinearProjection, i, a) = zero(eltype(a))
_projection_shift(p::SlopeIntercept, i, a) = p.intercepts[i]
_projection_shift(p::DifficultyDiscrimination, i, a) = p.difficulties[i] * sum(a)

function _preimage(p::Union{LinearPredictor, LinearProjection}, i, lo, hi)
    a = _item_weight(_weights(p), i)
    iszero(a) && return nothing
    if a isa AbstractVector
        shift = _projection_shift(p, i, a)
        return ProjectedDomain(a, lo + shift, hi + shift)
    end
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

function _domain_reference(bank, reference_point)
    n = domdims(bank)
    reference_point === nothing && return zeros(n)
    reference_point isa AbstractVector && length(reference_point) == n ||
        throw(DimensionMismatch("expected a reference point with $n coordinates"))
    all(isfinite, reference_point) || throw(ArgumentError("reference point must be finite"))
    reference_point
end

# Intersect the slab with the axis through r. A zero loading means the
# response never changes along this line, regardless of the other scores.
function _axis_bounds(domain::ProjectedDomain, r, z, d)
    a = domain.direction[d]
    iszero(a) && return nothing
    minmax(r[d] + (domain.left - z) / a, r[d] + (domain.right - z) / a)
end

function item_domain(::VectorContinuousDomain, ir::ItemResponse{<:ResponseItemBank};
        reference_point = nothing, mass = default_mass)
    r = _domain_reference(ir.item_bank, reference_point)
    domain = _transition_domain(ir, mass)
    domain === nothing && return fill(_domain_interval(nothing), length(r))
    z = dot(domain.direction, r)
    [_domain_interval(_axis_bounds(domain, r, z, d)) for d in eachindex(r)]
end

# Orthogonal projection gives points on the two hyperplanes. Sorting their
# coordinates independently would move the points off mixed-sign planes.
function _nearest_boundary_points(domain::ProjectedDomain, r)
    a = domain.direction
    z = dot(a, r)
    squared_norm = sum(x -> abs2(float(x)), a)
    project(t) = r .+ ((t - z) / squared_norm) .* a
    project(domain.left), project(domain.right)
end

function item_domain(ir::ItemResponse; reference_point = nothing, mass = default_mass)
    domain = DomainType(ir.item_bank)
    if domain isa VectorContinuousDomain && reference_point !== nothing
        r = _domain_reference(ir.item_bank, reference_point)
        slab = _transition_domain(ir, mass)
        return slab === nothing ? nothing : _nearest_boundary_points(slab, r)
    end
    item_domain(domain, ir; mass)
end
