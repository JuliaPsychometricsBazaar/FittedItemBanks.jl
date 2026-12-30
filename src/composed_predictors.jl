"""
    LinearProjection(weights)

Multiply a scalar ability by a per-item weight vector, or project a vector
ability onto an item-specific direction. Column `i` of
`weights` contains the coefficients of item `i`. The score is
`dot(θ, weights[:, i])`, with no centering or normalization.
"""
struct LinearProjection{A <: AbstractVecOrMat{<:Real}}
    weights::A
end

Base.length(p::LinearProjection) = size(p.weights, ndims(p.weights))
DomainType(::LinearProjection{<:AbstractVector}) = OneDimContinuousDomain()
DomainType(::LinearProjection{<:AbstractMatrix}) = VectorContinuousDomain()
domdims(::LinearProjection{<:AbstractVector}) = 0
domdims(p::LinearProjection{<:AbstractMatrix}) = size(p.weights, 1)
_weights(p::LinearProjection) = p.weights
item_params(p::LinearProjection, i) = (; weights = _item_weight(p.weights, i))

function _prepare_predictor(p::LinearProjection, i)
    weights = _item_weight(p.weights, i)
    θ -> _projection(θ, weights)
end

(p::LinearProjection)(i, θ) = _prepare_predictor(p, i)(θ)
_inverse_score(p::LinearProjection, i, z) = z / p.weights[i]

subset_view(p::LinearProjection, idxs) = LinearProjection(selectdim(p.weights, ndims(p.weights), idxs))
subset(p::LinearProjection, idxs) = LinearProjection(copy(subset_view(p, idxs).weights))
convert_parameter_type(T::Type, p::LinearProjection) =
    LinearProjection(convert(AbstractArray{T}, p.weights))

function _check_composition(outer, inner)
    length(outer) == length(inner) ||
        throw(DimensionMismatch("inner and outer predictors must have the same item count"))
    DomainType(outer) isa OneDimContinuousDomain && ScoreType(inner) isa ScalarScore ||
        throw(ArgumentError("the outer predictor requires scalar input and a scalar inner score"))
end

"""
    ComposedPredictor(outer, inner)

Evaluate `outer(i, inner(i, θ))` for each item `i`. Item-specific predictors
must have the same item count. The outer predictor must accept the inner
score shape. For example, [`CumulativeScores`](@ref) takes a vector of steps.
The inner predictor determines the ability domain.

Use [`LinearProjection`](@ref) as the inner predictor to apply a scalar curve
to multidimensional abilities. Apply the CDF once, after both predictors.
"""
struct ComposedPredictor{O, I}
    outer::O
    inner::I

    function ComposedPredictor(outer::O, inner::I) where {O, I}
        _check_composition(outer, inner)
        new{O, I}(outer, inner)
    end
end

ScoreType(p::ComposedPredictor) = ScoreType(p.outer)
num_scores(p::ComposedPredictor, i) = num_scores(p.outer, i)
Base.length(p::ComposedPredictor) = length(p.inner)
DomainType(p::ComposedPredictor) = DomainType(p.inner)
domdims(p::ComposedPredictor) = domdims(p.inner)

function item_params(p::ComposedPredictor, i)
    (; outer = item_params(p.outer, i), inner = item_params(p.inner, i))
end

(p::ComposedPredictor)(i, θ) = p.outer(i, p.inner(i, θ))

function _prepare_predictor(p::ComposedPredictor, i)
    _prepare_predictor(p.outer, i) ∘ _prepare_predictor(p.inner, i)
end

function subset(p::ComposedPredictor, idxs)
    ComposedPredictor(subset(p.outer, idxs), subset(p.inner, idxs))
end

function subset_view(p::ComposedPredictor, idxs)
    ComposedPredictor(subset_view(p.outer, idxs), subset_view(p.inner, idxs))
end

function convert_parameter_type(T::Type, p::ComposedPredictor)
    ComposedPredictor(convert_parameter_type(T, p.outer), convert_parameter_type(T, p.inner))
end

# Pull a score threshold back through each scalar curve before computing
# bounds in the ability domain of the innermost predictor.
function _score_boundary(p::ComposedPredictor, i, outcome, z)
    _score_boundary(p.inner, i, outcome, _score_boundary(p.outer, i, outcome, z))
end

function _projection_boundary(p::ComposedPredictor, i, outcome, z)
    _projection_boundary(p.inner, i, outcome, _score_boundary(p.outer, i, outcome, z))
end
