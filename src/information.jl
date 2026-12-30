# Resolve the default only when a calculation actually needs AD. ForwardDiffExt
# specializes this method for `nothing` when ForwardDiff is loaded.
function _ad_backend(backend)
    isnothing(backend) && throw(ArgumentError(
        "Load ForwardDiff or pass a DifferentiationInterface backend for this derivative."))
    backend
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
    f = _prepare_predictor(p, i)
    backend = _ad_backend(backend)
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

function predictor_value_and_derivative(p::ComposedPredictor, i, θ, backend)
    x, dx = predictor_value_and_derivative(p.inner, i, θ, backend)
    z, dz = predictor_value_and_derivative(p.outer, i, x, backend)
    # A vector of outer slopes times an inner gradient is an outer product.
    z, dz isa AbstractVector && dx isa AbstractVector ? dz * dx' : dz * dx
end

function predictor_value_and_derivative(p::ComposedPredictor{CumulativeScores}, i, θ, backend)
    x, dx = predictor_value_and_derivative(p.inner, i, θ, backend)
    # Accumulate along the step axis for both scalar and vector abilities.
    first_row = zeros(eltype(dx), 1, Base.tail(size(dx))...)
    p.outer(i, x), vcat(first_row, cumsum(dx; dims = 1))
end

# Rows are category scores ∂log(p)/∂x. Scale before squaring and omit
# impossible outcomes, whose log derivatives may be undefined.
_weighted_score(logp, d) = logp == -Inf ? zero(d) : exp(logp / 2) * d
function _score_information(logp, J)
    weighted = _weighted_score.(logp, J)
    weighted' * weighted
end

function _ad_information(f, x, backend)
    ad = _ad_backend(backend)
    logp, J = x isa Number ? DI.value_and_derivative(f, ad, x) : DI.value_and_jacobian(f, ad, x)
    _score_information(logp, J)
end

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
    _ad_information(x -> log_response_probabilities(r, x), η, backend)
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
    expected_item_information(ir::ItemResponse, θ[, backend])

Compute Fisher information about ability from one response to item `ir`.
Return a scalar for scalar ability or a square matrix for vector ability.
The response probabilities must be differentiable at `θ`. Categories of zero
probability contribute zero.

[`ResponseItemBank`](@ref) combines [`predictor_value_and_derivative`](@ref)
and [`response_information`](@ref). Analytical methods take precedence. An
optional DifferentiationInterface backend supplies missing component derivatives
or differentiates [`log_resp_vec`](@ref) for other differentiable banks.
Load ForwardDiff to enable the default backend when needed.
See also [`observed_item_information`](@ref).
"""
expected_item_information(ir::ItemResponse, θ) = expected_item_information(ir, θ, nothing)
expected_item_information(ir::ItemResponse, θ, backend) =
    _ad_information(log_resp_vec(ir), θ, backend)

expected_item_information(ir::ItemResponse{<:LogItemBank}, θ, backend) =
    expected_item_information(inner_item_response(ir), θ, backend)

function expected_item_information(ir::ItemResponse{<:ResponseItemBank}, θ, backend)
    bank = ir.item_bank
    η, J = predictor_value_and_derivative(bank.predictor, ir.index, θ, backend)
    _pullback_information(bank.response_function, η, J, backend)
end

function expected_item_information(ir::ItemResponse{<:GuessAndSlipItemBank{<:CdfItemBank}}, θ, backend)
    bank, i = ir.item_bank, ir.index
    if all(_omitted_asymptotes(bank))
        return expected_item_information(inner_item_response(ir), θ, backend)
    end
    inner = bank.inner_bank
    η, J = predictor_value_and_derivative(inner.predictor, i, θ, backend)
    g, s = bank.guesses[i], bank.slips[i]
    scale = irf_size(g, s)
    r = inner.response_function
    lq, lp = log_response_probabilities(r, η)
    pair = (_log_transform_irf(s, scale, lq), _log_transform_irf(g, scale, lp))
    info = _binary_information(pair, log(float(scale)) + logpdf(r.distribution, η))
    _pullback_information(info, J)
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
