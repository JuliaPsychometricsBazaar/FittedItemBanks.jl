function FixedGuessSlipItemBank(guess, slip, item_bank)
    guess, slip = promote(guess, slip)
    n = length(item_bank)
    GuessAndSlipItemBank(Fill(guess, n), Fill(slip, n), item_bank)
end

function GuessSlipItemBank(guesses, slips, item_bank)
    T = promote_type(eltype(guesses), eltype(slips))
    GuessAndSlipItemBank(
        convert(AbstractArray{T}, guesses), convert(AbstractArray{T}, slips), item_bank)
end

# TODO: 1PL

"""
Convenience function to construct an item bank of the standard 2-parameter
logistic single-dimensional IRT model.
"""
function ItemBank2PL(
        difficulties,
        discriminations::AbstractVector
)
    CdfItemBank(std_logistic, DifficultyDiscrimination(difficulties, discriminations))
end

"""
Convenience function to construct an item bank of the standard 3-parameter
logistic single-dimensional IRT model.
"""
function ItemBank3PL(
        difficulties,
        discriminations,
        guesses
)
    GuessItemBank(guesses, ItemBank2PL(difficulties, discriminations))
end

"""
Convenience function to construct an item bank of the standard 4-parameter
logistic single-dimensional IRT model.
The lower and upper asymptotes are `guess` and `1 - slip` for each item.
"""
function ItemBank4PL(
        difficulties,
        discriminations,
        guesses,
        slips
)
    GuessSlipItemBank(guesses, slips, ItemBank2PL(difficulties, discriminations))
end

"""
Convenience function to construct an item bank of the standard 2-parameter
logistic MIRT model.
"""
function ItemBankMirt2PL(
        difficulties,
        discriminations::AbstractMatrix
)
    CdfItemBank(std_logistic, DifficultyDiscrimination(difficulties, discriminations))
end

"""
Convenience function to construct an item bank of the standard 3-parameter
logistic MIRT model.
"""
function ItemBankMirt3PL(
        difficulties,
        discriminations,
        guesses
)
    GuessItemBank(guesses, ItemBankMirt2PL(difficulties, discriminations))
end

"""
Convenience function to construct an item bank of the standard 4-parameter
logistic MIRT model.
The lower and upper asymptotes are `guess` and `1 - slip` for each item.
"""
function ItemBankMirt4PL(
        difficulties,
        discriminations,
        guesses,
        slips
)
    GuessSlipItemBank(guesses, slips, ItemBankMirt2PL(difficulties, discriminations))
end

function ItemBankGPCM(
        discriminations,
        cut_points
)
    GPCMItemBank(discriminations, cut_points)
end

abstract type StdModelForm end
struct StdModel2PL <: StdModelForm end
struct StdModel3PL <: StdModelForm end
struct StdModel4PL <: StdModelForm end
params_per_item(::StdModel2PL) = 2
params_per_item(::StdModel3PL) = 3
params_per_item(::StdModel4PL) = 4

struct SimpleItemBankSpec{
    StdModelT <: StdModelForm, DomainTypeT <: DomainType, ResponseTypeT <: ResponseType}
    model::StdModelT
    domain::DomainTypeT
    response::ResponseTypeT
end

function constructor(::SimpleItemBankSpec{
        StdModel2PL, OneDimContinuousDomain, BooleanResponse})
    ItemBank2PL
end
function constructor(::SimpleItemBankSpec{
        StdModel3PL, OneDimContinuousDomain, BooleanResponse})
    ItemBank3PL
end
function constructor(::SimpleItemBankSpec{
        StdModel4PL, OneDimContinuousDomain, BooleanResponse})
    ItemBank4PL
end
function constructor(::SimpleItemBankSpec{
        StdModel2PL, VectorContinuousDomain, BooleanResponse})
    ItemBankMirt2PL
end
function constructor(::SimpleItemBankSpec{
        StdModel3PL, VectorContinuousDomain, BooleanResponse})
    ItemBankMirt3PL
end
function constructor(::SimpleItemBankSpec{
        StdModel4PL, VectorContinuousDomain, BooleanResponse})
    ItemBankMirt4PL
end
function constructor(::SimpleItemBankSpec{
        StdModel2PL, VectorContinuousDomain, MultinomialResponse})
    ItemBankGPCM
end
function constructor(::SimpleItemBankSpec{
        StdModel2PL, OneDimContinuousDomain, MultinomialResponse})
    (args...; kwargs...) -> OneDimensionItemBankAdapter(ItemBankGPCM(args...; kwargs...))
end

function ItemBank(spec::SimpleItemBankSpec, args...; kwargs...)
    constructor(spec)(args...; kwargs...)
end

@resumable function iterate_simple_item_bank_specs()
    for model in [StdModel2PL(), StdModel3PL(), StdModel4PL()]
        for domain in [VectorContinuousDomain(), OneDimContinuousDomain()]
            #responses::Vector{ResponseType} = [BooleanResponse()]
            responses = ResponseType[BooleanResponse()]
            if model isa StdModel2PL
                push!(responses, MultinomialResponse())
            end
            for response in responses
                spec = SimpleItemBankSpec(model, domain, response)
                @yield spec
            end
        end
    end
end

function spec_description(spec::SimpleItemBankSpec; level)
    if spec.response isa MultinomialResponse
        if spec.domain isa OneDimContinuousDomain
            if level == :long
                return "Generalized partial credit model"
            elseif level == :short
                return "GPCM"
            else
                return "gpcm"
            end
        else
            if level == :long
                return "Generalized partial credit model with multidimensional latent trait"
            elseif level == :short
                return "GPCM MIRT"
            else
                return "gpcm_mirt"
            end
        end
    else
        ppi = params_per_item(spec.model)
        if spec.domain isa OneDimContinuousDomain
            if level == :long
                return "$ppi parameter item bank with normal scaled logistic distribution"
            elseif level == :short
                return "$(ppi)PL $(dim)d"
            else
                return "$(ppi)pl_$(dim)d"
            end
        else
            if level == :long
                return "$ppi parameter multidimensional item bank with normal scaled logistic distribution"
            elseif level == :short
                return "$(ppi)PL MIRT $(dim)d"
            else
                return "$(ppi)pl_mirt_$(dim)d"
            end
        end
    end
end
