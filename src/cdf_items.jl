# Share the softplus term while retaining native log tails after exp underflows.
@inline _logcdf_response_pair(distribution, x) =
    SVector(logccdf(distribution, x), logcdf(distribution, x))

@inline function _logcdf_response_pair(distribution::Logistic, x)
    location, scale = params(distribution)
    z = _logistic_coordinate(x, location, scale)
    positive = z >= zero(z)
    small_z = ifelse(positive, -z, z)
    e = @inline exp(small_z)
    # exp is nonnegative; abs exposes that fact to LLVM's domain-check analysis.
    q = @inline log1p(abs(e))
    small = small_z - q
    large = -q
    SVector(ifelse(positive, small, large), ifelse(positive, large, small))
end

# Keep both ordinary tails: deriving a small CCDF as 1-CDF loses it when
# the CDF rounds to one. Other distributions retain their own tail algorithms.
@inline _cdf_response_pair(distribution, x) =
    SVector(ccdf(distribution, x), cdf(distribution, x))

@inline _logistic_coordinate(x, location, scale) = (x - location) / scale

# Dual-number scales must retain their derivative even when their value is one.
@inline function _logistic_coordinate(x::T, location::T, scale::T) where {
        T <: Union{Float32, Float64}}
    shifted = x - location
    isone(scale) ? shifted : shifted / scale
end

@inline function _cdf_response_pair(distribution::Logistic, x)
    location, scale = params(distribution)
    z = _logistic_coordinate(x, location, scale)
    positive = z >= zero(z)
    # Expose Base's exp implementation to vectorization of the caller's loop.
    e = @inline exp(ifelse(positive, -z, z))
    large = inv(one(e) + e)
    small = e * large
    SVector(ifelse(positive, small, large), ifelse(positive, large, small))
end

"""
    CdfItemBank(distribution, predictor)
    CdfItemBank(distribution; difficulties, discriminations)
    CdfItemBank(distribution; intercepts, slopes)

Boolean item bank with success probability `cdf(distribution, predictor(i, θ))`
for item `i` and ability `θ`. The predictor determines the ability domain.
For a linear predictor, supply exactly one keyword pair. A vector of slopes
or discriminations selects scalar abilities. A matrix selects vector abilities
with one column per item. Intercepts are subtracted from the projection.

See [`DifficultyDiscrimination`](@ref), [`SlopeIntercept`](@ref),
[`MonotonicPolynomial`](@ref) and [`BSplinePredictor`](@ref).

```julia
using FittedItemBanks, Distributions
p = DifficultyDiscrimination([0.3, -0.5], [1.2, 0.9])
logistic = CdfItemBank(Logistic(), p)
probit = CdfItemBank(Normal(), p)
```
"""
const CdfItemBank{D, P} = ResponseItemBank{BinaryCdf{D}, P}

CdfItemBank(distribution, predictor) = ResponseItemBank(BinaryCdf(distribution), predictor)

function CdfItemBank(distribution; difficulties = nothing, discriminations = nothing,
        intercepts = nothing, slopes = nothing)
    if difficulties !== nothing && discriminations !== nothing &&
            intercepts === nothing && slopes === nothing
        return CdfItemBank(distribution, DifficultyDiscrimination(difficulties, discriminations))
    elseif intercepts !== nothing && slopes !== nothing &&
            difficulties === nothing && discriminations === nothing
        return CdfItemBank(distribution, SlopeIntercept(intercepts, slopes))
    end
    throw(ArgumentError("supply exactly one pair of keywords, either difficulties and " *
                        "discriminations or intercepts and slopes"))
end

const LinearCdfItemBank = CdfItemBank{<:Any, <:LinearPredictor}
params_per_item(::LinearCdfItemBank) = 2

norm_abil(ir::ItemResponse{<:CdfItemBank}, θ) = ir.item_bank.predictor(ir.index, θ)

function resp(ir::ItemResponse{<:CdfItemBank}, θ)
    cdf(ir.item_bank.response_function.distribution, norm_abil(ir, θ))
end

function cresp(ir::ItemResponse{<:CdfItemBank}, θ)
    ccdf(ir.item_bank.response_function.distribution, norm_abil(ir, θ))
end

function density(ir::ItemResponse{<:CdfItemBank}, θ)
    pdf(ir.item_bank.response_function.distribution, norm_abil(ir, θ))
end

@inline function resp(ir::ItemResponse{<:CdfItemBank}, outcome::Bool, θ)
    outcome ? resp(ir, θ) : cresp(ir, θ)
end

@inline response_probabilities(r::BinaryCdf, score) = _cdf_response_pair(r.distribution, score)
@inline log_response_probabilities(r::BinaryCdf, score) =
    _logcdf_response_pair(r.distribution, score)

function log_resp(ir::ItemResponse{<:CdfItemBank}, outcome::Bool, θ)
    distribution = ir.item_bank.response_function.distribution
    z = norm_abil(ir, θ)
    outcome ? logcdf(distribution, z) : logccdf(distribution, z)
end

log_resp(ir::ItemResponse{<:CdfItemBank}, θ) = log_resp(ir, true, θ)

function item_response_category_uncertain(ir::ItemResponse{<:CdfItemBank}, outcome;
        mass = default_mass, kwargs...)
    z = quantile(ir.item_bank.response_function.distribution, outcome ? 1 - mass : mass)
    _score_interval(DomainType(ir.item_bank), ir.item_bank.predictor, ir.index, outcome, z;
        kwargs...)
end

const ScalarLinearCdfItemBank = CdfItemBank{<:Any, <:Union{
    DifficultyDiscrimination{<:Any, <:AbstractVector}, SlopeIntercept{<:Any, <:AbstractVector}}}

unnorm_abil(ir::ItemResponse{<:ScalarLinearCdfItemBank}, z) =
    _inverse_score(ir.item_bank.predictor, ir.index, z)
maxabilresp(::ItemResponse{<:ScalarLinearCdfItemBank}) = SVector(0.0, 1.0)
minabilresp(::ItemResponse{<:ScalarLinearCdfItemBank}) = SVector(1.0, 0.0)

# Preserve the direct MIRT item_domain method, which projects the reference
# point onto the two bounding hyperplanes instead of taking axial slices.
function item_domain(ir::ItemResponse{<:CdfItemBank};
        reference_point = nothing, mass = default_mass)
    domain = DomainType(ir.item_bank)
    if reference_point === nothing || domain isa OneDimContinuousDomain
        return item_domain(domain, ir; mass)
    end
    function nearest_point(outcome)
        z = quantile(ir.item_bank.response_function.distribution, outcome ? 1 - mass : mass)
        p, threshold = _projection_boundary(ir.item_bank.predictor, ir.index, outcome, z)
        a = _item_weight(_weights(p), ir.index)
        c0 = p(ir.index, reference_point)
        reference_point .+ ((threshold - c0) / sum(abs2, a)) .* a
    end
    left, right = nearest_point(false), nearest_point(true)
    return (min.(left, right), max.(left, right))
end
