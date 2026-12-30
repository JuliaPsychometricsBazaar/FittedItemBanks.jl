"""
$(TYPEDEF)

Wraps `inner_bank`, an item bank implementing [`log_resp`](@ref) and
[`log_resp_vec`](@ref), so that [`resp`](@ref) and [`resp_vec`](@ref) return
`LogarithmicNumbers.ULogarithmic` probabilities. These retain small probabilities
that would underflow in ordinary floating-point arithmetic. Item parameters,
log responses and prepared log evaluators come directly from the inner bank.
Subsetting and parameter conversion preserve the logarithmic wrapper.
"""
struct LogItemBank{ItemBankT <: AbstractItemBank} <: AbstractItemBank
    inner_bank::ItemBankT
end

inner_item_response(ir::ItemResponse{<:LogItemBank}) = ItemResponse(ir.item_bank.inner_bank, ir.index)

_transition_domain(ir::ItemResponse{<:LogItemBank}, mass) =
    _transition_domain(inner_item_response(ir), mass)

function resp(ir::ItemResponse{<:LogItemBank}, θ)
    exp(ULogarithmic, log_resp(inner_item_response(ir), θ))
end

function resp(ir::ItemResponse{<:LogItemBank}, response, θ)
    exp(ULogarithmic, log_resp(inner_item_response(ir), response, θ))
end

function resp_vec(ir::ItemResponse{<:LogItemBank}, θ)
    exp.(ULogarithmic, log_resp_vec(inner_item_response(ir), θ))
end

log_resp(ir::ItemResponse{<:LogItemBank}, θ) = log_resp(inner_item_response(ir), θ)
log_resp(ir::ItemResponse{<:LogItemBank}, response, θ) = log_resp(inner_item_response(ir), response, θ)
log_resp_vec(ir::ItemResponse{<:LogItemBank}, θ) = log_resp_vec(inner_item_response(ir), θ)
log_resp_vec(ir::ItemResponse{<:LogItemBank}) = log_resp_vec(inner_item_response(ir))

@forward LogItemBank.inner_bank Base.length, domdims, ResponseType, DomainType, item_params

subset(bank::LogItemBank, idxs) = LogItemBank(subset(bank.inner_bank, idxs))
subset_view(bank::LogItemBank, idxs) = LogItemBank(subset_view(bank.inner_bank, idxs))
convert_parameter_type(T::Type, bank::LogItemBank) =
    LogItemBank(convert_parameter_type(T, bank.inner_bank))

num_response_categories(ir::ItemResponse{<:LogItemBank}) = num_response_categories(inner_item_response(ir))
