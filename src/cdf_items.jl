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

Boolean item bank with success probability `cdf(distribution, predictor(i, θ))`
for item `i` and ability `θ`. The predictor determines the ability domain.
See [`DifficultyDiscrimination`](@ref), [`SlopeIntercept`](@ref),
[`MonotonicPolynomial`](@ref) and [`BSplinePredictor`](@ref).

```julia
using FittedItemBanks, Distributions
p = DifficultyDiscrimination([0.3, -0.5], [1.2, 0.9])
logistic = CdfItemBank(Logistic(), p)
probit = CdfItemBank(Normal(), p)
```
"""
struct CdfItemBank{D <: ContinuousUnivariateDistribution, P} <: AbstractItemBank
    distribution::D
    predictor::P
end

# Keep the original constructors and dispatch on each of the four specializations.
"""Scalar [`CdfItemBank`](@ref) with a [`DifficultyDiscrimination`](@ref) predictor."""
const TransferItemBank{D, B, A <: AbstractVector} = CdfItemBank{D, DifficultyDiscrimination{B, A}}
"""Vector [`CdfItemBank`](@ref) with a [`DifficultyDiscrimination`](@ref) predictor."""
const CdfMirtItemBank{D, B, A <: AbstractMatrix} = CdfItemBank{D, DifficultyDiscrimination{B, A}}
"""Scalar [`CdfItemBank`](@ref) with a [`SlopeIntercept`](@ref) predictor."""
const SlopeInterceptTransferItemBank{D, B, A <: AbstractVector} = CdfItemBank{D, SlopeIntercept{B, A}}
"""Vector [`CdfItemBank`](@ref) with a [`SlopeIntercept`](@ref) predictor."""
const SlopeInterceptMirtItemBank{D, B, A <: AbstractMatrix} = CdfItemBank{D, SlopeIntercept{B, A}}

const LinearCdfItemBank = CdfItemBank{<:Any, <:LinearPredictor}
params_per_item(::LinearCdfItemBank) = 2

Base.length(bank::CdfItemBank) = length(bank.predictor)
DomainType(bank::CdfItemBank) = DomainType(bank.predictor)
domdims(bank::CdfItemBank) = domdims(bank.predictor)
ResponseType(::CdfItemBank) = BooleanResponse()
num_response_categories(::ItemResponse{<:CdfItemBank}) = 2
item_params(bank::CdfItemBank, i) = item_params(bank.predictor, i)

function subset(bank::CdfItemBank, idxs)
    CdfItemBank(bank.distribution, subset(bank.predictor, idxs))
end

function subset_view(bank::CdfItemBank, idxs)
    CdfItemBank(bank.distribution, subset_view(bank.predictor, idxs))
end

function convert_parameter_type(T::Type, bank::CdfItemBank{D}) where {D}
    CdfItemBank(convert(constructorof(D){T}, bank.distribution),
        convert_parameter_type(T, bank.predictor))
end

norm_abil(ir::ItemResponse{<:CdfItemBank}, θ) = ir.item_bank.predictor(ir.index, θ)

function resp(ir::ItemResponse{<:CdfItemBank}, θ)
    cdf(ir.item_bank.distribution, norm_abil(ir, θ))
end

function cresp(ir::ItemResponse{<:CdfItemBank}, θ)
    ccdf(ir.item_bank.distribution, norm_abil(ir, θ))
end

function density(ir::ItemResponse{<:CdfItemBank}, θ)
    pdf(ir.item_bank.distribution, norm_abil(ir, θ))
end

@inline function resp(ir::ItemResponse{<:CdfItemBank}, outcome::Bool, θ)
    outcome ? resp(ir, θ) : cresp(ir, θ)
end

@inline function resp_vec(ir::ItemResponse{<:CdfItemBank}, θ)
    _cdf_response_pair(ir.item_bank.distribution, norm_abil(ir, θ))
end

function log_resp(ir::ItemResponse{<:CdfItemBank}, outcome::Bool, θ)
    distribution = ir.item_bank.distribution
    z = norm_abil(ir, θ)
    outcome ? logcdf(distribution, z) : logccdf(distribution, z)
end

log_resp(ir::ItemResponse{<:CdfItemBank}, θ) = log_resp(ir, true, θ)

@inline function log_resp_vec(ir::ItemResponse{<:CdfItemBank}, θ)
    _logcdf_response_pair(ir.item_bank.distribution, norm_abil(ir, θ))
end

function log_resp_vec(ir::ItemResponse{<:CdfItemBank})
    distribution = ir.item_bank.distribution
    predict = _prepare_predictor(ir.item_bank.predictor, ir.index)
    θ -> _logcdf_response_pair(distribution, predict(θ))
end

function item_response_category_uncertain(ir::ItemResponse{<:CdfItemBank}, outcome;
        mass = default_mass, kwargs...)
    z = quantile(ir.item_bank.distribution, outcome ? 1 - mass : mass)
    _score_interval(DomainType(ir.item_bank), ir.item_bank.predictor, ir.index, outcome, z;
        kwargs...)
end

const ScalarLinearCdfItemBank = Union{TransferItemBank, SlopeInterceptTransferItemBank}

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
        z = quantile(ir.item_bank.distribution, outcome ? 1 - mass : mass)
        p, threshold = _projection_boundary(ir.item_bank.predictor, ir.index, outcome, z)
        a = _item_weight(_weights(p), ir.index)
        c0 = p(ir.index, reference_point)
        reference_point .+ ((threshold - c0) / sum(abs2, a)) .* a
    end
    left, right = nearest_point(false), nearest_point(true)
    return (min.(left, right), max.(left, right))
end
