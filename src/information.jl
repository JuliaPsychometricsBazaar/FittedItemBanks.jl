abstract type DifferentiationStrategy end

"""
    PreferAnalytical()

Use analytical methods wherever available and automatic differentiation (AD)
for missing derivatives. This is the default for [`expected_item_information`](@ref).
"""
struct PreferAnalytical <: DifferentiationStrategy end

"""
    AnalyticalOnly()

Require analytical methods throughout [`expected_item_information`](@ref).
Throw an `ArgumentError` at the first component that would need AD.
"""
struct AnalyticalOnly <: DifferentiationStrategy end

"""
    AutomaticOnly()

Compute [`expected_item_information`](@ref) by differentiating the complete
[`log_resp_vec`](@ref) evaluator with respect to ability.
"""
struct AutomaticOnly <: DifferentiationStrategy end

"""
    ComponentwiseAutomatic()

Use AD separately for each predictor stage, response function and guess/slip
transformation, then combine derivatives by the chain rule. A bank without
exposed components is differentiated as a single function.
"""
struct ComponentwiseAutomatic <: DifferentiationStrategy end

# Resolve the default only when a calculation actually needs AD. ForwardDiffExt
# specializes this method for `nothing` when ForwardDiff is loaded.
function _ad_backend(backend)
    isnothing(backend) && throw(ArgumentError(
        "Load ForwardDiff or pass a DifferentiationInterface backend for this derivative."))
    backend
end

# Pass a disabled backend through the existing analytical extension methods.
# The default backend must never be resolved on this path.
struct _NoAD end
_fallback_backend(backend, component) = _ad_backend(backend)
function _fallback_backend(::_NoAD, component)
    throw(ArgumentError("AnalyticalOnly() requires an analytical method for $(typeof(component))"))
end

"""
    FittedItemBanks.predictor_value_and_derivative(p, i, θ[, backend])

Return the score `p(i, θ)` and its derivative with respect to ability.
For scalar ability the derivative has the same shape as the score. For vector
ability it is a gradient vector for a scalar score, or a Jacobian with one row
per score and one column per ability dimension.

Specialize the four-argument method for a custom predictor. The last argument
selects a DifferentiationInterface backend for any missing derivatives. Load
ForwardDiff to enable the default backend.
"""
predictor_value_and_derivative(p, i, θ) = predictor_value_and_derivative(p, i, θ, nothing)

function predictor_value_and_derivative(p, i, θ, backend)
    _ad_predictor(p, i, θ, _fallback_backend(backend, p))
end

function _ad_predictor(p, i, θ, backend)
    f = _prepare_predictor(p, i)
    if θ isa Number
        DI.value_and_derivative(f, backend, θ)
    elseif ScoreType(p) isa ScalarScore
        DI.value_and_gradient(f, backend, θ)
    else
        DI.value_and_jacobian(f, backend, θ)
    end
end

function predictor_value_and_derivative(p::Union{LinearPredictor, LinearProjection}, i, θ, backend)
    p(i, θ), _item_weight(_weights(p), i)
end

function predictor_value_and_derivative(p::MonotonicPolynomial, i, θ, backend)
    # Differentiate the current coefficients, including edits through subset_view.
    b = p.bs[i]
    value = last(b)
    slope = zero(value)
    for j in (lastindex(b) - 1):-1:firstindex(b)
        slope = muladd(θ, slope, value)
        value = muladd(θ, value, b[j])
    end
    muladd(θ, value, p.xis[i]), muladd(θ, slope, value)
end

function predictor_value_and_derivative(p::BSplinePredictor, i, θ, backend)
    basis = bsplines_cubic_extrap(p.bases[i], θ, AllDerivatives(2))
    coefficient_sum(d) = sum(j -> basis[j, d] * p.params[i][j], axes(basis, 1))
    coefficient_sum(0), coefficient_sum(1)
end

function predictor_value_and_derivative(p::Thresholds, i, θ, backend)
    z = p(i, θ)
    z, Fill(one(eltype(z)), length(z))
end

predictor_value_and_derivative(p::NominalScores, i, θ, backend) = p(i, θ), p.ranks[i]

# Two vectors represent a scalar intermediate between vector input and output.
_chain(dz, dx) = dz * dx
_chain(dz::AbstractVector, dx::AbstractVector) = dz * dx'

function predictor_value_and_derivative(p::ComposedPredictor, i, θ, backend)
    x, dx = predictor_value_and_derivative(p.inner, i, θ, backend)
    z, dz = predictor_value_and_derivative(p.outer, i, x, backend)
    z, _chain(dz, dx)
end

function predictor_value_and_derivative(p::ComposedPredictor{CumulativeScores}, i, θ, backend)
    x, dx = predictor_value_and_derivative(p.inner, i, θ, backend)
    p.outer(i, x), _cumulative_derivative(dx)
end

function _cumulative_derivative(dx)
    # Accumulate along the step axis for both scalar and vector abilities.
    first_row = zeros(eltype(dx), 1, Base.tail(size(dx))...)
    vcat(first_row, cumsum(dx; dims = 1))
end

# Keep the gradient of the innermost scalar score separate. Subsequent
# derivatives then act on that scalar, even when they produce many logits.
function _predictor_parts(derivative, p, i, θ, backend)
    z, dz = derivative(p, i, θ, backend)
    if θ isa AbstractVector && z isa Number
        return z, one(z), dz
    end
    z, dz, nothing
end

function _predictor_parts(derivative, p::ComposedPredictor, i, θ, backend)
    x, dx, direction = _predictor_parts(derivative, p.inner, i, θ, backend)
    # Componentwise AD differentiates even the cumulative sum. The analytical
    # path can accumulate the derivatives directly without a square Jacobian.
    if p.outer isa CumulativeScores && derivative === predictor_value_and_derivative
        return p.outer(i, x), _cumulative_derivative(dx), direction
    end
    # Outer predictors take a scalar input, except for vector-to-vector
    # CumulativeScores. Only the inner branch can introduce a direction.
    z, dz, _ = _predictor_parts(derivative, p.outer, i, x, backend)
    z, _chain(dz, dx), direction
end

# Rows are category scores ∂log(p)/∂x. Scale before squaring and omit
# impossible outcomes, whose log derivatives may be undefined.
_weighted_score(logp, d) = logp == -Inf ? zero(d) : exp(logp / 2) * d
function _score_information(logp, J)
    weighted = _weighted_score.(logp, J)
    weighted' * weighted
end

_ad_log_response(f, x::Number, ad) = DI.value_and_derivative(f, ad, x)
_ad_log_response(f, x::AbstractVector, ad) = DI.value_and_jacobian(f, ad, x)

"""
    response_information(r, η[, backend])

Compute Fisher information with respect to the input scores `η` of response
function `r`. A scalar score gives a scalar. A vector of scores gives a square
matrix with one row per score. [`Softmax`](@ref) returns a symmetric matrix,
and [`CumulativeCdf`](@ref) returns a symmetric tridiagonal matrix.

For custom response functions, specialize the three-argument method or provide
`FittedItemBanks.log_response_probabilities(r, η)` for automatic differentiation.
See [`expected_item_information`](@ref) for backend selection.
"""
response_information(r, η) = response_information(r, η, nothing)

function response_information(r, η, backend)
    ad = _fallback_backend(backend, r)
    _score_information(_ad_log_response(x -> log_response_probabilities(r, x), η, ad)...)
end

# For a binary response the information on the score scale is f²/(p*q).
# Subtract in log space before exponentiating to retain both tails.
function _binary_information(logp, logf)
    lq, lp = logp
    (lp == -Inf || lq == -Inf) ? zero(logf) : exp((logf - lp) + (logf - lq))
end

function response_information(r::BinaryCdf, η, backend)
    _binary_information(log_response_probabilities(r, η), logpdf(r.distribution, η))
end

function response_information(r::BinaryCdf{<:Logistic}, η, backend)
    q, p = response_probabilities(r, η)
    _, scale = params(r.distribution)
    p * q / abs2(scale)
end

function response_information(r::Softmax, η, backend)
    p = response_probabilities(r, η)
    # diag(p) - p*p'. Sum the other categories to retain the diagonal
    # when a dominant probability rounds to one.
    info = zeros(eltype(p), length(p), length(p))
    for j in eachindex(p), i in 1:(j - 1)
        weight = p[i] * p[j]
        info[i, j] = -weight
        info[i, i] += weight
        info[j, j] += weight
    end
    Symmetric(info, :U)
end

# Boundary j contributes -left[j] and +right[j] to adjacent rows of
# diag(1/√p) * ∂p/∂η. Evaluate the ratios before leaving log space.
_scaled_density(logf, logp) = logp == -Inf ? zero(logf) : exp(logf - logp / 2)
function _boundary_weights(r::CumulativeCdf, η)
    logp = log_response_probabilities(r, η)
    logf = logpdf.(Ref(r.distribution), η)
    left = _scaled_density.(logf, @view logp[1:end-1])
    right = _scaled_density.(logf, @view logp[2:end])
    left, right
end

function response_information(r::CumulativeCdf, η, backend)
    left, right = _boundary_weights(r, η)
    diag = abs2.(left) .+ abs2.(right)
    offdiag = @views -right[1:end-1] .* left[2:end]
    SymTridiagonal(diag, offdiag)
end

# Scalar scores use a gradient vector rather than a one-row Jacobian.
_pullback_information(info::Number, J) = (info * J) * J'
_pullback_information(info::AbstractMatrix, J) = J' * (info * J)
_pullback_information(r, η, J, backend) =
    _pullback_information(response_information(r, η, backend), J)

# Fuse J' * Iη * J for categorical responses to avoid a dense K×K matrix
# or cancellation between large neighboring entries for narrow intervals.
function _pullback_information(r::Softmax, η, J, backend)
    logp = log_response_probabilities(r, η)
    mean_slope = sum(exp.(logp) .* J; dims = 1)
    _score_information(logp, J .- mean_slope)
end

function _pullback_information(r::CumulativeCdf, η, J, backend)
    left, right = _boundary_weights(r, η)
    T = promote_type(eltype(left), eltype(J))
    weighted = zeros(T, length(η) + 1, Base.tail(size(J))...)
    selectdim(weighted, 1, 1:length(η)) .-= left .* J
    selectdim(weighted, 1, 2:length(η)+1) .+= right .* J
    weighted' * weighted
end

"""
    RankOneInformation(weight, direction)

Represent the expected information matrix `weight * direction * direction'`
without forming the outer product. The direction need not have unit length.
Zero weight represents zero information. Use `Matrix(info)` to materialize it
or [`add_information!`](@ref) to accumulate it directly.

The direction can be a view into item parameters. Treat it as read-only and
recompute the factor after editing the bank.
"""
struct RankOneInformation{W <: Number, V <: AbstractVector}
    weight::W
    direction::V
end

function Base.Matrix(info::RankOneInformation)
    a = info.direction
    [(info.weight * x) * conj(y) for x in a, y in a]
end

"""
    add_information!(A::AbstractMatrix, info::RankOneInformation)
    add_information!(A::AbstractMatrix, info::AbstractMatrix)

Add one item's information to the writable square matrix `A` and return `A`.
Both triangles are updated. The axes of `A` must match the information matrix.

Accept either result of [`expected_item_information_factor`](@ref) for vector
ability. A [`RankOneInformation`](@ref) update adds the weighted outer product
directly without constructing a temporary matrix. For scalar ability, use
ordinary addition.
"""
function add_information!(A::AbstractMatrix, info::RankOneInformation)
    a = info.direction
    axes(A) == (axes(a, 1), axes(a, 1)) ||
        throw(DimensionMismatch("accumulator axes must match the direction on both dimensions"))
    iszero(info.weight) && return A
    # Fuse the update and apply the weight before multiplying integer slopes.
    A .+= (info.weight .* a) .* a'
end

function add_information!(A::AbstractMatrix, info::AbstractMatrix)
    axes(A, 1) == axes(A, 2) && axes(A) == axes(info) ||
        throw(DimensionMismatch("information and accumulator must have matching square axes"))
    A .+= info
end

_materialize_information(info) = info
_materialize_information(info::RankOneInformation) = Matrix(info)
_factor_information(info, ::Nothing) = info
_factor_information(weight, direction::AbstractVector) = RankOneInformation(weight, direction)
_scale_information(c, info) = c * info
_scale_information(c, info::RankOneInformation) = RankOneInformation(c * info.weight, info.direction)
Base.zero(info::RankOneInformation) = RankOneInformation(zero(info.weight), info.direction)

"""
    expected_item_information(ir::ItemResponse, θ[, backend]; strategy = PreferAnalytical())
    expected_item_information(ir::ItemResponse, θ, strategy::DifferentiationStrategy[, backend])

Compute Fisher information about ability from one response to item `ir`.
Return a scalar for scalar ability or a square matrix for vector ability.
The response probabilities must be differentiable at `θ`. Categories of zero
probability contribute zero.

[`PreferAnalytical`](@ref) combines [`predictor_value_and_derivative`](@ref)
and [`response_information`](@ref) for a [`ResponseItemBank`](@ref), using AD
for missing derivatives. Choose [`AnalyticalOnly`](@ref) to forbid AD,
[`AutomaticOnly`](@ref) to differentiate the entire bank, or
[`ComponentwiseAutomatic`](@ref) to differentiate each component separately.
Pass a DifferentiationInterface backend or load ForwardDiff to enable the
default backend. The backend is consulted only when the strategy requires AD.
See also [`expected_item_information_factor`](@ref) and [`observed_item_information`](@ref).
"""
function expected_item_information(ir::ItemResponse, θ, backend = nothing;
        strategy::DifferentiationStrategy = PreferAnalytical())
    _materialize_information(expected_item_information_factor(ir, θ, strategy, backend))
end

expected_item_information(ir::ItemResponse, θ, strategy::DifferentiationStrategy, backend = nothing) =
    _materialize_information(expected_item_information_factor(ir, θ, strategy, backend))

"""
    expected_item_information_factor(ir::ItemResponse, θ[, backend]; strategy = PreferAnalytical())
    expected_item_information_factor(ir::ItemResponse, θ, strategy::DifferentiationStrategy[, backend])

Compute [`expected_item_information`](@ref) while preserving a known rank-one
factorization for vector abilities. Return [`RankOneInformation`](@ref) when
the calculation passes through a shared scalar predictor. For a linear
projection followed by scalar curves, the direction is the original projection
and the weight includes the squared derivatives of the curves.

Scalar abilities give a scalar. Calculations without an exposed scalar
predictor, including [`AutomaticOnly`](@ref), give a matrix for vector
abilities. No numerical rank test is performed. The differentiation strategies
and backend arguments are the same as for [`expected_item_information`](@ref).
"""
function expected_item_information_factor(ir::ItemResponse, θ, backend = nothing;
        strategy::DifferentiationStrategy = PreferAnalytical())
    _expected_information(strategy, ir, θ, backend)
end

expected_item_information_factor(ir::ItemResponse, θ, strategy::DifferentiationStrategy,
    backend = nothing) = _expected_information(strategy, ir, θ, backend)

_expected_information(::PreferAnalytical, ir, θ, backend) = _model_information(ir, θ, backend)
_expected_information(::AnalyticalOnly, ir, θ, backend) = _model_information(ir, θ, _NoAD())

function _expected_information(::AutomaticOnly, ir, θ, backend)
    _score_information(_ad_log_response(log_resp_vec(ir), θ, _ad_backend(backend))...)
end

function _expected_information(::ComponentwiseAutomatic, ir, θ, backend)
    logp, J, direction = _component_log_response(ir, θ, _ad_backend(backend))
    _factor_information(_score_information(logp, J), direction)
end

function _component_log_response(ir, θ, ad)
    logp, J = _ad_log_response(log_resp_vec(ir), θ, ad)
    logp, J, nothing
end
_component_log_response(ir::ItemResponse{<:LogItemBank}, θ, ad) =
    _component_log_response(inner_item_response(ir), θ, ad)

function _component_log_response(ir::ItemResponse{<:ResponseItemBank}, θ, ad)
    bank = ir.item_bank
    η, J, direction = _predictor_parts(_ad_predictor, bank.predictor, ir.index, θ, ad)
    f = x -> log_response_probabilities(bank.response_function, x)
    logp, D = _ad_log_response(f, η, ad)
    logp, _chain(D, J), direction
end

function _component_log_response(ir::ItemResponse{<:GuessAndSlipItemBank}, θ, ad)
    inner, J, direction = _component_log_response(inner_item_response(ir), θ, ad)
    all(_omitted_asymptotes(ir.item_bank)) && return inner, J, direction
    logp, D = _ad_log_response(_prepare_log_transform(ir), inner, ad)
    logp, D * J, direction
end

_model_information(ir, θ, backend) = last(_logp_and_information(ir, θ, backend))

# Carry log probabilities through nested Boolean wrappers so each predictor
# (or opaque bank's AD fallback) is evaluated just once.
function _logp_and_information(ir, θ, backend)
    ad = _fallback_backend(backend, ir.item_bank)
    logp, J = _ad_log_response(log_resp_vec(ir), θ, ad)
    logp, _score_information(logp, J)
end

_model_information(ir::ItemResponse{<:LogItemBank}, θ, backend) =
    _model_information(inner_item_response(ir), θ, backend)
_logp_and_information(ir::ItemResponse{<:LogItemBank}, θ, backend) =
    _logp_and_information(inner_item_response(ir), θ, backend)

function _scores_and_information(ir::ItemResponse{<:ResponseItemBank}, θ, backend)
    bank = ir.item_bank
    η, J, direction = _predictor_parts(predictor_value_and_derivative, bank.predictor,
        ir.index, θ, backend)
    info = _pullback_information(bank.response_function, η, J, backend)
    η, _factor_information(info, direction)
end

function _logp_and_information(ir::ItemResponse{<:ResponseItemBank}, θ, backend)
    η, info = _scores_and_information(ir, θ, backend)
    log_response_probabilities(ir.item_bank.response_function, η), info
end

_model_information(ir::ItemResponse{<:ResponseItemBank}, θ, backend) =
    last(_scores_and_information(ir, θ, backend))

# Separate the shared scalar input from the category-specific transformation.
# Standalone Thresholds and NominalScores act directly on scalar ability.
_category_input(p, i, θ, backend) = (p, θ, one(θ), nothing)
function _category_input(p::ComposedPredictor, i, θ, backend)
    z, slope, direction = _predictor_parts(predictor_value_and_derivative, p.inner, i, θ, backend)
    p.outer, z, slope, direction
end

# Each logit has slope rank[k] * slope on the shared scalar scale.
function _rank_information(logits, ranks, slope, direction)
    logp = log_response_probabilities(Softmax(), logits)
    # Shift by the modal rank to keep small differences and exact ties.
    center = one(eltype(logp)) * ranks[argmax(logp)]
    μ = sum(k -> exp(logp[k]) * (ranks[k] - center), eachindex(logp))
    variance = sum(eachindex(logp)) do k
        abs2(_weighted_score(logp[k], (ranks[k] - center) - μ))
    end
    _factor_information(_pullback_information(variance, slope), direction)
end

function _model_information(ir::ItemResponse{<:PartialCreditBank}, θ, backend)
    p, i = ir.item_bank.predictor, ir.index
    steps, z, slope, direction = _category_input(p.inner, i, θ, backend)
    logits = p.outer(i, steps(i, z))
    _rank_information(logits, 0:(length(logits) - 1), slope, direction)
end

function _model_information(ir::ItemResponse{<:NominalScoreBank}, θ, backend)
    i = ir.index
    scores, z, slope, direction = _category_input(ir.item_bank.predictor, i, θ, backend)
    _rank_information(scores(i, z), scores.ranks[i], slope, direction)
end

# Constant wrappers skip evaluation entirely. Retain the same projection
# column as a nonconstant item when available, even through nested wrappers.
_fixed_direction(model, i, fallback) = fallback
_fixed_direction(bank::Union{GuessAndSlipItemBank, LogItemBank}, i, fallback) =
    _fixed_direction(bank.inner_bank, i, fallback)
_fixed_direction(bank::ResponseItemBank, i, fallback) =
    _fixed_direction(bank.predictor, i, fallback)
_fixed_direction(p::ComposedPredictor, i, fallback) = _fixed_direction(p.inner, i, fallback)
_fixed_direction(p::Union{LinearPredictor, LinearProjection}, i, fallback) =
    _item_weight(_weights(p), i)

function _logp_and_information(ir::ItemResponse{<:GuessAndSlipItemBank}, θ, backend)
    bank, i = ir.item_bank, ir.index
    inner = inner_item_response(ir)
    g, s = bank.guesses[i], bank.slips[i]
    iszero(g) && iszero(s) && return _logp_and_information(inner, θ, backend)
    scale = irf_size(g, s)
    if iszero(scale)
        # A constant item needs no derivative, even for an opaque inner bank.
        T = promote_type(typeof(float(scale)), eltype(θ))
        pair = SVector(log(T(s)), log(T(g)))
        θ isa Number && return pair, zero(T)
        direction = _fixed_direction(inner.item_bank, i, Zeros{T}(length(θ)))
        return pair, RankOneInformation(zero(T), direction)
    end

    logp, info = _logp_and_information(inner, θ, backend)
    pair = _prepare_log_transform(ir)(logp)
    # For P = g + scale*p, multiply by (scale*p/P) * (scale*q/Q).
    # Keep each ratio in log space and avoid 0/0 for deterministic inputs.
    any(==(-Inf), logp) && return pair, zero(info)
    logscale = log(float(scale))
    factor = exp((logscale + logp[1] - pair[1]) + (logscale + logp[2] - pair[2]))
    pair, _scale_information(factor, info)
end

"""
    observed_item_information(ir::ItemResponse, outcome, θ[, backend])

Return the negative second derivative (scalar ability) or negative Hessian
(vector ability) of [`log_resp`](@ref) for a specified response. The outcome
must have positive probability and its log probability must be twice
differentiable at `θ`. Load ForwardDiff or pass a DifferentiationInterface
backend supporting second derivatives. Unlike [`expected_item_information`](@ref),
observed information can be negative.
"""
function observed_item_information(ir::ItemResponse, outcome, θ::Number, backend = nothing)
    -DI.second_derivative(x -> log_resp(ir, outcome, x), _ad_backend(backend), θ)
end

function observed_item_information(ir::ItemResponse, outcome, θ::AbstractVector, backend = nothing)
    -DI.hessian(x -> log_resp(ir, outcome, x), _ad_backend(backend), θ)
end
