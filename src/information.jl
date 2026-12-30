"""
    FittedItemBanks.predictor_value_and_derivative(p, i, θ)

Return the score `p(i, θ)` and its derivative with respect to ability.
For scalar ability the derivative has the same shape as the score. For vector
ability it is a gradient vector for a scalar score, or a Jacobian with one row
per score and one column per ability dimension.

Specialize this method for a custom predictor to supply an analytical derivative
to [`expected_item_information`](@ref). The fallback uses ForwardDiff through
DifferentiationInterface.
"""
function predictor_value_and_derivative(p, i, θ)
    f = _prepare_predictor(p, i)
    backend = DI.AutoForwardDiff()
    if θ isa Number
        DI.value_and_derivative(f, backend, θ)
    elseif ScoreType(p) isa ScalarScore
        DI.value_and_gradient(f, backend, θ)
    else
        DI.value_and_jacobian(f, backend, θ)
    end
end

function predictor_value_and_derivative(p::Union{LinearPredictor, LinearProjection}, i, θ)
    p(i, θ), _item_weight(_weights(p), i)
end

function predictor_value_and_derivative(p::MonotonicPolynomial, i, θ)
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

function predictor_value_and_derivative(p::BSplinePredictor, i, θ)
    basis = bsplines_cubic_extrap(p.bases[i], θ, AllDerivatives(2))
    coefficient_sum(d) = sum(j -> basis[j, d] * p.params[i][j], axes(basis, 1))
    coefficient_sum(0), coefficient_sum(1)
end

function predictor_value_and_derivative(p::Thresholds, i, θ)
    z = p(i, θ)
    z, Fill(one(eltype(z)), length(z))
end

predictor_value_and_derivative(p::NominalScores, i, θ) = p(i, θ), p.ranks[i]

function predictor_value_and_derivative(p::ComposedPredictor, i, θ)
    x, dx = predictor_value_and_derivative(p.inner, i, θ)
    z, dz = predictor_value_and_derivative(p.outer, i, x)
    # A vector of outer slopes times an inner gradient is an outer product.
    z, dz isa AbstractVector && dx isa AbstractVector ? dz * dx' : dz * dx
end

function predictor_value_and_derivative(p::ComposedPredictor{CumulativeScores}, i, θ)
    x, dx = predictor_value_and_derivative(p.inner, i, θ)
    # Accumulate along the step axis for both scalar and vector abilities.
    first_row = zeros(eltype(dx), 1, Base.tail(size(dx))...)
    p.outer(i, x), vcat(first_row, cumsum(dx; dims = 1))
end

"""
    expected_item_information(ir::ItemResponse, θ[, backend])

Compute Fisher information about ability from one response to item `ir`.
Return a scalar for scalar ability or a square matrix for vector ability.
The response probabilities must be differentiable at `θ`.

Built-in parametric models combine predictor derivatives with response-function
derivatives. Other banks use first derivatives of [`log_resp_vec`](@ref) via
DifferentiationInterface with ForwardDiff. Passing an explicit AD backend
selects this generic calculation for any bank. Categories of zero probability
contribute zero. See also [`observed_item_information`](@ref).
"""
expected_item_information(ir::ItemResponse, θ) =
    expected_item_information(ir, θ, DI.AutoForwardDiff())

function expected_item_information(ir::ItemResponse, θ::Number, backend)
    logp, d = DI.value_and_derivative(log_resp_vec(ir), backend, θ)
    _score_information(logp, d)
end

function expected_item_information(ir::ItemResponse, θ::AbstractVector, backend)
    logp, J = DI.value_and_jacobian(log_resp_vec(ir), backend, θ)
    _score_information(logp, J)
end

# Rows are category scores ∂log(p)/∂θ. Scale before squaring and omit
# impossible outcomes, whose log derivatives may be undefined.
_weighted_score(logp, d) = logp == -Inf ? zero(d) : exp(logp / 2) * d
function _score_information(logp, J)
    weighted = _weighted_score.(logp, J)
    weighted' * weighted
end

expected_item_information(ir::ItemResponse{<:LogItemBank}, θ) =
    expected_item_information(inner_item_response(ir), θ)

function expected_item_information(ir::ItemResponse{<:Union{CdfItemBank, CategoricalItemBank}}, θ)
    bank = ir.item_bank
    z, dz = predictor_value_and_derivative(bank.predictor, ir.index, θ)
    _response_information(bank.response_function, z, dz)
end

# For a binary response the information on the score scale is f²/(p*q).
# Work in log space so neither squaring a small density nor subtracting a
# probability from one can lose the tail.
function _binary_information(logp, logf, dz)
    lp, lq = logp
    weight = (lp == -Inf || lq == -Inf) ? zero(logf) : exp((logf - lp) + (logf - lq))
    (weight * dz) * dz'
end

function _response_information(r::BinaryCdf, z, dz)
    _binary_information(log_response_probabilities(r, z), logpdf(r.distribution, z), dz)
end

function _response_information(r::BinaryCdf{<:Logistic}, z, dz)
    q, p = response_probabilities(r, z)
    _, scale = params(r.distribution)
    ((p * q / abs2(scale)) * dz) * dz'
end

function expected_item_information(ir::ItemResponse{<:GuessAndSlipItemBank{<:CdfItemBank}}, θ)
    bank, i = ir.item_bank, ir.index
    all(_omitted_asymptotes(bank)) && return expected_item_information(inner_item_response(ir), θ)
    inner = bank.inner_bank
    z, dz = predictor_value_and_derivative(inner.predictor, i, θ)
    g, s = bank.guesses[i], bank.slips[i]
    scale = irf_size(g, s)
    r = inner.response_function
    lq, lp = log_response_probabilities(r, z)
    pair = (_log_transform_irf(s, scale, lq), _log_transform_irf(g, scale, lp))
    _binary_information(pair, log(float(scale)) + logpdf(r.distribution, z), dz)
end

function _response_information(r::Softmax, z, dz)
    logp = log_response_probabilities(r, z)
    # Each category's log derivative is its logit slope minus the mean slope.
    mean_slope = sum(exp.(logp) .* dz; dims = 1)
    _score_information(logp, dz .- mean_slope)
end

function _response_information(r::CumulativeCdf, z, dz)
    logp = log_response_probabilities(r, z)
    logf = logpdf.(Ref(r.distribution), z)
    # Boundary j contributes opposite signs to categories j and j+1.
    # Form ∂p/√p directly so we never divide by an underflowed probability.
    weighted = zeros(promote_type(eltype(logp), eltype(dz)), length(logp), Base.tail(size(dz))...)
    for j in eachindex(z), k in (j, j + 1)
        logp[k] == -Inf && continue
        factor = exp(logf[j] - logp[k] / 2)
        selectdim(weighted, 1, k) .+= (k == j ? -factor : factor) .* selectdim(dz, 1, j)
    end
    weighted' * weighted
end

"""
    observed_item_information(ir::ItemResponse, outcome, θ[, backend])

Return the negative second derivative (scalar ability) or negative Hessian
(vector ability) of [`log_resp`](@ref) for a specified response. The outcome
must have positive probability and its log probability must be twice
differentiable at `θ`. Uses DifferentiationInterface with ForwardDiff by default.
Unlike [`expected_item_information`](@ref), observed information can be negative.
"""
function observed_item_information(ir::ItemResponse, outcome, θ::Number, backend = DI.AutoForwardDiff())
    -DI.second_derivative(x -> log_resp(ir, outcome, x), backend, θ)
end

function observed_item_information(ir::ItemResponse, outcome, θ::AbstractVector, backend = DI.AutoForwardDiff())
    -DI.hessian(x -> log_resp(ir, outcome, x), backend, θ)
end
