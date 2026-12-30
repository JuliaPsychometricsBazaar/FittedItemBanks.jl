# Fixed values and omitted parameters both use constant storage. Only the
# latter use Zeros, so an explicit zero still counts as a model parameter.
_asymptote_values(::Nothing, T, n) = Zeros{T}(n)
_asymptote_values(x::Real, T, n) = Fill(convert(T, x), n)
function _asymptote_values(xs::AbstractVector{<:Real}, T, n)
    length(xs) == n || throw(DimensionMismatch("expected $n values, got $(length(xs))"))
    convert(AbstractVector{T}, xs)
end

"""
    GuessAndSlipItemBank(inner_bank; guesses = nothing, slips = nothing)

Transform a Boolean bank's success probability `p` to
`guess + (1 - guess - slip) * p`. A scalar applies to all items, a vector
supplies one value per item, and an omitted parameter contributes zero.
The two parameters can use different forms and are promoted to a common
numeric type. Supply nonnegative values with `guess + slip <= 1`.

For example, `GuessAndSlipItemBank(bank; guesses = 0.25, slips = [0.1, 0.05])`
uses a shared guessing probability and separate slips for two items.
"""
struct GuessAndSlipItemBank{
    InnerItemBankT <: AbstractItemBank,
    ParamT <: Real,
    GuessArrayT <: AbstractVector{ParamT},
    SlipArrayT <: AbstractVector{ParamT}
} <: AbstractItemBank
    guesses::GuessArrayT
    slips::SlipArrayT
    inner_bank::InnerItemBankT

    function GuessAndSlipItemBank(inner_bank::AbstractItemBank; guesses = nothing, slips = nothing)
        ResponseType(inner_bank) isa BooleanResponse ||
            throw(ArgumentError("guess and slip require a Boolean item bank"))
        T = if guesses === nothing
            slips === nothing ? Int : eltype(slips)
        elseif slips === nothing
            eltype(guesses)
        else
            promote_type(eltype(guesses), eltype(slips))
        end
        n = length(inner_bank)
        g = _asymptote_values(guesses, T, n)
        s = _asymptote_values(slips, T, n)
        new{typeof(inner_bank), T, typeof(g), typeof(s)}(g, s, inner_bank)
    end
end

# ConstructionBase passes fields in storage order when rebuilding a wrapper.
ConstructionBase.constructorof(::Type{<:GuessAndSlipItemBank}) =
    (guesses, slips, inner_bank) -> GuessAndSlipItemBank(inner_bank; guesses, slips)

function irf_size(guess, slip)
    guess, slip = promote(guess, slip)
    # Keep both outcomes symmetric and preserve zero when guess + slip == 1.
    # Sequential subtraction can give a negative scale for e.g. 0.8 and 0.2.
    return one(guess) - (guess + slip)
end

@inline function transform_irf_y(guess, slip, y)
    guess + irf_size(guess, slip) * y
end

@inline function transform_irf_y(ir::ItemResponse{<:GuessAndSlipItemBank}, response, y)
    guess = ir.item_bank.guesses[ir.index]
    slip = ir.item_bank.slips[ir.index]
    if response
        transform_irf_y(guess, slip, y)
    else
        transform_irf_y(slip, guess, y)
    end
end

@forward GuessAndSlipItemBank.inner_bank Base.length, domdims

function subset(item_bank::GuessAndSlipItemBank, idxs)
    GuessAndSlipItemBank(subset(item_bank.inner_bank, idxs);
        guesses = item_bank.guesses[idxs], slips = item_bank.slips[idxs])
end

@views function subset_view(item_bank::GuessAndSlipItemBank, idxs)
    GuessAndSlipItemBank(subset_view(item_bank.inner_bank, idxs);
        guesses = item_bank.guesses[idxs], slips = item_bank.slips[idxs])
end

function _omitted_asymptotes(bank::GuessAndSlipItemBank)
    (; guesses = bank.guesses isa Zeros, slips = bank.slips isa Zeros)
end

function item_params(item_bank::GuessAndSlipItemBank, idx)
    params = item_params(item_bank.inner_bank, idx)
    omitted = _omitted_asymptotes(item_bank)
    guess = omitted.guesses ? (;) : (; guess = item_bank.guesses[idx])
    slip = omitted.slips ? (;) : (; slip = item_bank.slips[idx])
    (; params..., guess..., slip...)
end

function convert_parameter_type(T::Type, item_bank::GuessAndSlipItemBank)
    # Keep Zeros arrays, which identify omitted guess or slip parameters.
    GuessAndSlipItemBank(convert_parameter_type(T, item_bank.inner_bank);
        guesses = convert(AbstractArray{T}, item_bank.guesses),
        slips = convert(AbstractArray{T}, item_bank.slips))
end

DomainType(item_bank::GuessAndSlipItemBank) = DomainType(item_bank.inner_bank)
ResponseType(item_bank::GuessAndSlipItemBank) = ResponseType(item_bank.inner_bank)
function inner_item_response(ir::ItemResponse{<: GuessAndSlipItemBank})
    ItemResponse(ir.item_bank.inner_bank, ir.index)
end
num_response_categories(ir::ItemResponse{<:GuessAndSlipItemBank}) = 2

function resp(ir::ItemResponse{<:GuessAndSlipItemBank}, θ)
    resp(ir, true, θ)
end

@inline function resp(ir::ItemResponse{<:GuessAndSlipItemBank}, response, θ)
    transform_irf_y(ir, response, resp(inner_item_response(ir), response, θ))
end

@inline function resp_vec(ir::ItemResponse{<:GuessAndSlipItemBank}, θ)
    r = resp_vec(inner_item_response(ir), θ)
    SVector(transform_irf_y(ir, false, r[1]), transform_irf_y(ir, true, r[2]))
end

function _transition_domain(ir::ItemResponse{<:GuessAndSlipItemBank}, mass)
    bank, i = ir.item_bank, ir.index
    # Both the distance from a limiting distribution and the full change
    # scale by 1 - guess - slip. At zero scale there is no transition.
    iszero(irf_size(bank.guesses[i], bank.slips[i])) && return nothing
    _transition_domain(inner_item_response(ir), mass)
end

function maxabilresp(ir::ItemResponse{<:GuessAndSlipItemBank})
    r = maxabilresp(inner_item_response(ir))
    SVector(transform_irf_y(ir, false, r[1]), transform_irf_y(ir, true, r[2]))
end

function minabilresp(ir::ItemResponse{<:GuessAndSlipItemBank})
    r = minabilresp(inner_item_response(ir))
    SVector(transform_irf_y(ir, false, r[1]), transform_irf_y(ir, true, r[2]))
end

# Combine an inner log-probability with the guess/slip affine transform.
#
# The outer probability for an outcome with offset `offset` (guess for a true
# response, slip for a false response) and `scale = 1 - guess - slip` is
# `offset + scale * exp(inner_logp)`. Working in log space with `logaddexp`
# avoids reconstructing the inner probability, so this stays finite even when
# the inner probability underflows.
@inline function _log_transform_irf(offset, scale, inner_logp)
    # The result is a log-probability and so is at most zero. `logaddexp` can
    # return a tiny positive value when `offset + scale` rounds to exactly one.
    _log_transform_irf_logs(log(float(offset)), log(float(scale)), inner_logp)
end

@inline function _log_transform_irf_logs(log_offset, log_scale, inner_logp)
    # A zero scale makes the response constant. For an impossible outcome
    # both log terms are -Inf, even when their AD partials differ.
    log_scale == -Inf && return log_offset + zero(inner_logp)
    logp = _log_response_sum(log_offset, log_scale + inner_logp)
    return min(logp, zero(logp))
end

# A stable log sum with the elementary calls exposed to the caller's grid loop.
# Keep the finite equal-input difference intact for automatic differentiation.
@inline function _log_response_sum(a, b)
    a, b = promote(a, b)
    larger_a = a >= b
    hi = ifelse(larger_a, a, b)
    difference = ifelse(larger_a, b - a, a - b)
    difference = ifelse(isinf(a) & (a == b), zero(difference), difference)
    e = @inline exp(difference)
    # Redundant numerically, but lets LLVM eliminate log1p's throwing branch.
    correction = @inline log1p(abs(e))
    hi + correction
end

function log_resp(ir::ItemResponse{<:GuessAndSlipItemBank}, response, θ)
    # Omitted parameters have no precision of their own. Avoid widening the
    # inner log probabilities through log(float(0)) when both are absent.
    all(_omitted_asymptotes(ir.item_bank)) &&
        return log_resp(inner_item_response(ir), response, θ)
    guess = ir.item_bank.guesses[ir.index]
    slip = ir.item_bank.slips[ir.index]
    scale = irf_size(guess, slip)
    offset = response ? guess : slip
    inner_logp = log_resp(inner_item_response(ir), response, θ)
    return _log_transform_irf(offset, scale, inner_logp)
end

log_resp(ir::ItemResponse{<:GuessAndSlipItemBank}, θ) = log_resp(ir, true, θ)

function _prepare_log_transform(ir::ItemResponse{<:GuessAndSlipItemBank})
    guess = ir.item_bank.guesses[ir.index]
    slip = ir.item_bank.slips[ir.index]
    log_guess, log_slip = log(float(guess)), log(float(slip))
    log_scale = log(float(irf_size(guess, slip)))
    pair -> SVector(_log_transform_irf_logs(log_slip, log_scale, pair[1]),
        _log_transform_irf_logs(log_guess, log_scale, pair[2]))
end

function log_resp_vec(ir::ItemResponse{<:GuessAndSlipItemBank})
    inner = log_resp_vec(inner_item_response(ir))
    all(_omitted_asymptotes(ir.item_bank)) && return inner
    transform = _prepare_log_transform(ir)
    θ -> transform(@inline inner(θ))
end

@inline function log_resp_vec(ir::ItemResponse{<:GuessAndSlipItemBank}, θ)
    all(_omitted_asymptotes(ir.item_bank)) && return log_resp_vec(inner_item_response(ir), θ)
    guess = ir.item_bank.guesses[ir.index]
    slip = ir.item_bank.slips[ir.index]
    scale = irf_size(guess, slip)
    inner = log_resp_vec(inner_item_response(ir), θ)
    return SVector(
        _log_transform_irf(slip, scale, inner[1]),
        _log_transform_irf(guess, scale, inner[2])
    )
end

function params_per_item(item_bank::GuessAndSlipItemBank{<: LinearCdfItemBank})
    omitted = _omitted_asymptotes(item_bank)
    params_per_item(item_bank.inner_bank) + !omitted.guesses + !omitted.slips
end
