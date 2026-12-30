"""Shape of a predictor's output, independent of the ability domain."""
abstract type ScoreType end
"""A single real-valued score per item and ability."""
struct ScalarScore <: ScoreType end
"""A vector of scores per item and ability."""
struct VectorScore <: ScoreType end

# Predictors with vector output specialize ScoreType to return VectorScore().
ScoreType(p) = ScalarScore()

"""
Base type for response functions in [`ResponseItemBank`](@ref). Implement
[`response_probabilities`](@ref) and [`log_response_probabilities`](@ref) to
map predictor scores to outcomes. A custom [`response_information`](@ref)
method can provide analytical information on the score scale.
"""
abstract type AbstractResponseFunction end

"""
    FittedItemBanks.response_probabilities(r, η)

Return the vector of category probabilities for response function `r` at
predictor scores `η`, in the order used by [`resp_vec`](@ref).
"""
function response_probabilities end

"""
    FittedItemBanks.log_response_probabilities(r, η)

Return category log probabilities in the order used by [`log_resp_vec`](@ref).
Compute these directly in log space to retain small tails. The fallback for
[`response_information`](@ref) differentiates this function with respect to `η`.
"""
function log_response_probabilities end

"""
    BinaryCdf(distribution)

Map a scalar score to Boolean probabilities in the order `[false, true]`.
"""
struct BinaryCdf{D <: ContinuousUnivariateDistribution} <: AbstractResponseFunction
    distribution::D
end

"""
    CumulativeCdf(distribution)

Graded response function. The CDF of score `k` is the probability of a
response above category `k`. Requires strictly increasing [`Thresholds`](@ref).
"""
struct CumulativeCdf{D <: ContinuousUnivariateDistribution} <: AbstractResponseFunction
    distribution::D
end

"""
    Softmax()

Normalize a vector of category logits. For adjacent-category logits,
first apply [`CumulativeScores`](@ref) to the step scores.
"""
struct Softmax <: AbstractResponseFunction end

ResponseType(::BinaryCdf) = BooleanResponse()
ResponseType(::Union{Softmax, CumulativeCdf}) = MultinomialResponse()

# Response functions with constraints on predictor shape can validate them here.
_validate_response(::AbstractResponseFunction, p) = nothing

function _validate_response(::BinaryCdf, p)
    ScoreType(p) isa ScalarScore || throw(ArgumentError("BinaryCdf requires scalar scores"))
end

function _validate_response(::Softmax, p)
    ScoreType(p) isa VectorScore || throw(ArgumentError("Softmax requires category logits"))
end

"""
    ResponseItemBank(response_function, predictor)

Evaluate `predictor(i, θ)` and transform the result into response probabilities.
The predictor determines the ability domain. The response function determines
the response type and category ordering.
"""
struct ResponseItemBank{R <: AbstractResponseFunction, P} <: AbstractItemBank
    response_function::R
    predictor::P

    function ResponseItemBank(r::R, p::P) where {R <: AbstractResponseFunction, P}
        _validate_response(r, p)
        new{R, P}(r, p)
    end
end

Base.length(bank::ResponseItemBank) = length(bank.predictor)
DomainType(bank::ResponseItemBank) = DomainType(bank.predictor)
domdims(bank::ResponseItemBank) = domdims(bank.predictor)
ResponseType(bank::ResponseItemBank) = ResponseType(bank.response_function)
item_params(bank::ResponseItemBank, i) = item_params(bank.predictor, i)

function subset(bank::ResponseItemBank, idxs)
    ResponseItemBank(bank.response_function, subset(bank.predictor, idxs))
end

function subset_view(bank::ResponseItemBank, idxs)
    ResponseItemBank(bank.response_function, subset_view(bank.predictor, idxs))
end

function convert_parameter_type(T::Type, bank::ResponseItemBank)
    ResponseItemBank(convert_parameter_type(T, bank.response_function),
        convert_parameter_type(T, bank.predictor))
end

convert_parameter_type(::Type, r::Softmax) = r
function convert_parameter_type(T::Type, r::Union{BinaryCdf, CumulativeCdf})
    dist = r.distribution
    constructorof(typeof(r))(convert(constructorof(typeof(dist)){T}, dist))
end

_category_count(::BinaryCdf, p, i) = 2
_category_count(::Softmax, p, i) = num_scores(p, i)
_category_count(::CumulativeCdf, p, i) = num_scores(p, i) + 1

function num_response_categories(ir::ItemResponse{<:ResponseItemBank})
    bank = ir.item_bank
    _category_count(bank.response_function, bank.predictor, ir.index)
end

@inline function resp_vec(ir::ItemResponse{<:ResponseItemBank}, θ)
    bank = ir.item_bank
    response_probabilities(bank.response_function, bank.predictor(ir.index, θ))
end

@inline function log_resp_vec(ir::ItemResponse{<:ResponseItemBank}, θ)
    bank = ir.item_bank
    log_response_probabilities(bank.response_function, bank.predictor(ir.index, θ))
end

function log_resp_vec(ir::ItemResponse{<:ResponseItemBank})
    r = ir.item_bank.response_function
    predict = _prepare_predictor(ir.item_bank.predictor, ir.index)
    θ -> log_response_probabilities(r, predict(θ))
end

const CategoricalItemBank = ResponseItemBank{<:Union{Softmax, CumulativeCdf}}
resp(ir::ItemResponse{<:CategoricalItemBank}, k::Integer, θ) = resp_vec(ir, θ)[k]
log_resp(ir::ItemResponse{<:CategoricalItemBank}, k::Integer, θ) = log_resp_vec(ir, θ)[k]

function response_probabilities(::Softmax, scores)
    weights = exp.(scores .- maximum(scores))
    weights ./ sum(weights)
end

function log_response_probabilities(::Softmax, scores)
    shifted = scores .- maximum(scores)
    shifted .- logsumexp(shifted)
end

# Use the smaller tail for each interior category. Subtracting ordinary CDFs
# loses the category once both endpoints round to one.
function _log_interval_probability(dist, hi, lo)
    upper = logcdf(dist, hi)
    if upper < -log(2)
        logsubexp(upper, logcdf(dist, lo))
    else
        logsubexp(logccdf(dist, lo), logccdf(dist, hi))
    end
end

function log_response_probabilities(r::CumulativeCdf, scores)
    dist = r.distribution
    map(1:(length(scores) + 1)) do k
        k == 1 && return logccdf(dist, first(scores))
        k > length(scores) && return logcdf(dist, last(scores))
        _log_interval_probability(dist, scores[k - 1], scores[k])
    end
end

response_probabilities(r::CumulativeCdf, scores) = exp.(log_response_probabilities(r, scores))
