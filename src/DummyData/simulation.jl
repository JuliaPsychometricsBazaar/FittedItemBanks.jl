"""
    dummy_abilities([rng], bank, num_testees = 30)

Draw independent standard normal abilities for a continuous item bank.
Scalar abilities form a vector. Vector abilities form a matrix with one
column per testee, including for one-dimensional vector banks.
"""
function dummy_abilities(rng::AbstractRNG, bank::AbstractItemBank, num_testees::Integer = default_num_testees)
    domain = DomainType(bank)
    if domain isa OneDimContinuousDomain
        return randn(rng, num_testees)
    elseif domain isa VectorContinuousDomain
        return randn(rng, domdims(bank), num_testees)
    end
    throw(ArgumentError("normal ability draws require a continuous bank; smooth a discrete bank first"))
end

dummy_abilities(bank::AbstractItemBank, args...) =
    dummy_abilities(Random.default_rng(), bank, args...)

function _testees(bank, abilities)
    if DomainType(bank) isa VectorContinuousDomain
        dims = domdims(bank)
        abilities isa AbstractMatrix && size(abilities, 1) == dims ||
            throw(DimensionMismatch("expected a matrix with $dims rows, one column per testee"))
        return eachcol(abilities)
    end
    abilities isa AbstractVector || throw(DimensionMismatch("expected a vector of scalar abilities"))
    abilities
end

_response_type(::BooleanResponse) = Bool
_response_type(::MultinomialResponse) = Int

_draw(rng, ::BooleanResponse, ir, θ) = rand(rng) < last(resp_vec(ir, θ))

function _draw(rng, ::MultinomialResponse, ir, θ)
    # Keep the original precision when converting logarithmic probabilities
    # so Categorical checks the sum with the appropriate tolerance.
    weights = float(resp_vec(ir, θ))
    responses(ir)[rand(rng, Categorical(weights))]
end

"""
    dummy_responses([rng], bank, abilities)

Sample an items-by-testees matrix using the supplied abilities. Boolean
banks return `Bool` values. Multinomial banks return the integer category
labels from `responses` for each item. Use a vector of scalar abilities or a
matrix whose columns are vector abilities, as in [`dummy_abilities`](@ref).
"""
function dummy_responses(rng::AbstractRNG, bank::AbstractItemBank, abilities::AbstractVecOrMat{<:Real})
    testees = _testees(bank, abilities)
    kind = ResponseType(bank)
    result = Matrix{_response_type(kind)}(undef, length(bank), length(testees))
    for i in eachindex(bank)
        ir = ItemResponse(bank, i)
        for (j, θ) in enumerate(testees)
            result[i, j] = _draw(rng, kind, ir, θ)
        end
    end
    result
end

dummy_responses(bank::AbstractItemBank, abilities) =
    dummy_responses(Random.default_rng(), bank, abilities)

"""
    dummy_full([rng], bank; num_testees = 30)
    dummy_full([rng], constructor, args...; num_questions = 8000, num_testees = 30)

Return `(bank, abilities, responses)` for a supplied bank or one drawn with
[`dummy_item_bank`](@ref). For a constructor, extra positional arguments
follow the item count in the call to `dummy_item_bank`.
"""
function dummy_full(rng::AbstractRNG, bank::AbstractItemBank; num_testees = default_num_testees)
    abilities = dummy_abilities(rng, bank, num_testees)
    bank, abilities, dummy_responses(rng, bank, abilities)
end

function dummy_full(rng::AbstractRNG, constructor::Union{Type, Function}, args...;
        num_questions = default_num_questions, num_testees = default_num_testees)
    bank = dummy_item_bank(rng, constructor, num_questions, args...)
    dummy_full(rng, bank; num_testees)
end

dummy_full(source::Union{AbstractItemBank, Type, Function}, args...; kwargs...) =
    dummy_full(Random.default_rng(), source, args...; kwargs...)
