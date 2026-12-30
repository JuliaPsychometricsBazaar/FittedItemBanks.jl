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

_ordered_bounds(::Nothing) = (-Inf, Inf)
_ordered_bounds(bounds) = minmax(bounds...)
_domain_interval(bounds) = IntervalUnion((Interval(_ordered_bounds(bounds)...),))

function _domain_mass(thresh)
    thresh === nothing && return default_mass
    thresh isa Real && 0 < thresh < 0.5 ||
        throw(DomainError(thresh, "tail tolerance must be strictly between 0 and 0.5"))
    thresh
end

function item_domain(::Union{OneDimContinuousDomain, DiscreteIndexableDomain}, ir::ItemResponse;
        mass = default_mass)
    _domain_interval(_transition_domain(ir, _domain_mass(mass)))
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

function item_domain(::VectorContinuousDomain, ir::ItemResponse;
        reference_point = nothing, mass = default_mass)
    r = _domain_reference(ir.item_bank, reference_point)
    domain = _transition_domain(ir, _domain_mass(mass))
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

"""
    item_domain(ir; mass = default_mass, reference_point = nothing)

Return the item's transition interval or its coordinate slices at the origin.
For a vector ability with an explicit reference point, return the nearest
points on the two bounding hyperplanes in score order, or `nothing` for a
constant item. Use `item_bank_domain(bank; items = [i], reference_point)`
for coordinate bounds through a nonzero reference point.
"""
function item_domain(ir::ItemResponse; reference_point = nothing, mass = default_mass)
    domain = DomainType(ir.item_bank)
    if reference_point !== nothing
        domain isa VectorContinuousDomain ||
            throw(ArgumentError("reference_point requires a vector ability"))
        r = _domain_reference(ir.item_bank, reference_point)
        slab = _transition_domain(ir, _domain_mass(mass))
        return slab === nothing ? nothing : _nearest_boundary_points(slab, r)
    end
    item_domain(domain, ir; mass)
end

"""
    item_bank_domain(bank; items = eachindex(bank), thresh = 0.01,
                     zero_symmetric = false, reference_point = nothing)

Return `(lo, hi)` covering the transition ranges of the selected items.
For monotone transitions, `thresh` bounds the total variation distance to
each limiting response distribution as a fraction of the distance between
the limits. Use `0 < thresh < 0.5`. Splines use their outer knots and sampled
items use their grid endpoints.

Scalar abilities give scalar bounds. Vector abilities give one bound per
coordinate, varying that coordinate alone through `reference_point` (the
origin by default). These are absolute coordinates. Use `zero_symmetric = true`
to extend each range symmetrically around zero.

An item constant along a coordinate contributes no bounds there. With no
active items on that coordinate the range is `(-Inf, Inf)`. An empty selection
gives `NaN` bounds, with the same shape as for a nonempty selection.
"""
function item_bank_domain(bank::AbstractItemBank; items = eachindex(bank),
        thresh = nothing, zero_symmetric = false, reference_point = nothing)
    item_bank_domain(DomainType(bank), bank; items, thresh, zero_symmetric, reference_point)
end

# Merge only active transitions, without constructing the union of all
# intermediate intervals. Keep empty selections distinct from constant items.
function _extend_bounds(bounds, next)
    next === nothing && return bounds
    lo, hi = minmax(next...)
    bounds === nothing && return (lo, hi)
    min(bounds[1], lo), max(bounds[2], hi)
end

function _finish_bounds(bounds, selected, zero_symmetric)
    selected || return (NaN, NaN)
    lo, hi = _ordered_bounds(bounds)
    zero_symmetric || return (lo, hi)
    radius = max(abs(lo), abs(hi))
    -radius, radius
end

function item_bank_domain(::Union{OneDimContinuousDomain, DiscreteIndexableDomain},
        bank::AbstractItemBank; items = eachindex(bank), thresh = nothing,
        zero_symmetric = false, reference_point = nothing)
    reference_point === nothing || throw(ArgumentError("reference_point requires a vector ability"))
    mass = _domain_mass(thresh)
    bounds = nothing
    selected = false
    for i in items
        selected = true
        bounds = _extend_bounds(bounds, _transition_domain(ItemResponse(bank, i), mass))
    end
    _finish_bounds(bounds, selected, zero_symmetric)
end

function item_bank_domain(::VectorContinuousDomain, bank::AbstractItemBank;
        items = eachindex(bank), thresh = nothing, zero_symmetric = false,
        reference_point = nothing)
    mass = _domain_mass(thresh)
    r = _domain_reference(bank, reference_point)
    bounds = nothing
    selected = false
    for i in items
        selected = true
        domain = _transition_domain(ItemResponse(bank, i), mass)
        domain === nothing && continue
        z = dot(domain.direction, r)
        # Allocate once, using the projected score type to preserve precision.
        if bounds === nothing
            T = promote_type(Float64, typeof(z), typeof(domain.left), typeof(domain.right))
            bounds = Vector{Union{Nothing, Tuple{T, T}}}(nothing, length(r))
        end
        for d in eachindex(bounds)
            bounds[d] = _extend_bounds(bounds[d], _axis_bounds(domain, r, z, d))
        end
    end
    if bounds === nothing
        lo, hi = _finish_bounds(nothing, selected, zero_symmetric)
        return fill(lo, length(r)), fill(hi, length(r))
    end
    ranges = [_finish_bounds(b, selected, zero_symmetric) for b in bounds]
    first.(ranges), last.(ranges)
end
