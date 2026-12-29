function monopoly_coefficients(omega, xi, alphas, taus)
    k = length(alphas)
    λ = exp(omega)
    βs = exp.(taus)
    prev_as = zeros(2k + 1)
    as = zeros(2k + 1)
    prev_as[1] = as[1] = λ
    for i in 1:k
        for j in 1:(2i + 1)
            as[j] = prev_as[j]
            if j > 1
                as[j] += prev_as[j - 1] * -2alphas[i]
                if j > 2
                    as[j] += prev_as[j - 2] * (alphas[i]^2 + βs[i])
                end
            end
        end
        (as, prev_as) = (prev_as, as)
    end
    as = prev_as
    bs = [a / t for (a, t) in zip(as, 1:(2k + 1))]
    return (as, xi, bs)
end

"""
    MonotonicPolynomial(as, xis, bs)
    MonotonicPolynomial(xis, bs)

For item `i`, predict `xis[i] + b₁θ + b₂θ² + …` with coefficients `bs[i]`
in ascending order. The optional `as[i]` stores the coefficients of its
derivative. Supply increasing polynomials so that a score has a unique inverse.

 * [*Maximum Marginal Likelihood Estimation of a Monotonic Polynomial Generalized Partial Credit Model
     with Applications to Multiple Group Analysis*,
    Falk, C.F., Cai, L. (2016).
    Psychometrika.
   ](https://doi.org/10.1007/s11336-014-9428-7)
"""
struct MonotonicPolynomial{A <: AbstractVector, X <: AbstractVector, B <: AbstractVector}
    as::A
    xis::X
    bs::B

    function MonotonicPolynomial(as::A, xis::X, bs::B) where {
            A <: AbstractVector, X <: AbstractVector, B <: AbstractVector}
        length(as) == length(xis) == length(bs) ||
            throw(DimensionMismatch("expected one polynomial and derivative per item"))
        new{A, X, B}(as, xis, bs)
    end
end

function MonotonicPolynomial(xis, bs)
    MonotonicPolynomial([eachindex(b) .* b for b in bs], xis, bs)
end

Base.length(p::MonotonicPolynomial) = length(p.xis)
DomainType(::MonotonicPolynomial) = OneDimContinuousDomain()
domdims(::MonotonicPolynomial) = 0

function item_params(p::MonotonicPolynomial, i)
    (; a = p.as[i], xi = p.xis[i], b = p.bs[i])
end

function _prepare_predictor(p::MonotonicPolynomial, i)
    xi, b = p.xis[i], p.bs[i]
    θ -> muladd(θ, evalpoly(θ, b), xi)
end

(p::MonotonicPolynomial)(i, θ) = _prepare_predictor(p, i)(θ)

function _inverse_score(p::MonotonicPolynomial, i, z)
    poly = Polynomial([p.xis[i] - z, p.bs[i]...])
    for root in roots(poly)
        isreal(root) && return real(root)
    end
    throw(DomainError(z, "the polynomial for item $i has no real inverse at this score"))
end

function subset(p::MonotonicPolynomial, idxs)
    MonotonicPolynomial(copy.(p.as[idxs]), p.xis[idxs], copy.(p.bs[idxs]))
end

@views function subset_view(p::MonotonicPolynomial, idxs)
    MonotonicPolynomial(p.as[idxs], p.xis[idxs], p.bs[idxs])
end

function convert_parameter_type(T::Type, p::MonotonicPolynomial)
    MonotonicPolynomial([T.(a) for a in p.as], T.(p.xis), [T.(b) for b in p.bs])
end

"""
    MonopolyItemBank(as, xis, bs)

Logistic [`CdfItemBank`](@ref) with a [`MonotonicPolynomial`](@ref) predictor.
"""
const MonopolyItemBank = CdfItemBank{<:Logistic, <:MonotonicPolynomial}
MonopolyItemBank(as, xis, bs) = CdfItemBank(std_logistic, MonotonicPolynomial(as, xis, bs))
