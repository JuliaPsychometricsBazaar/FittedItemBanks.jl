const CategoryParameters = AbstractVector{<:AbstractVector{<:Real}}

"""
    NominalScores(ranks, cut_points)

Map a scalar score `z` to category logits `rank[k] * (z + cut_point[k])`.
Supply one vector of ranks and cut points per item, or matrices with one
column per item. Compose with a scalar-valued predictor and [`Softmax`](@ref)
to obtain nominal response probabilities.
"""
struct NominalScores{R <: CategoryParameters, C <: CategoryParameters}
    ranks::R
    cut_points::C

    function NominalScores(ranks::R, cuts::C) where {R <: CategoryParameters, C <: CategoryParameters}
        length(ranks) == length(cuts) ||
            throw(DimensionMismatch("expected ranks and cut points for each item"))
        for i in eachindex(ranks, cuts)
            length(ranks[i]) == length(cuts[i]) > 0 ||
                throw(DimensionMismatch("expected one rank and cut point per category for item $i"))
        end
        new{R, C}(ranks, cuts)
    end
end

NominalScores(ranks::AbstractMatrix, cuts::AbstractMatrix) =
    NominalScores(eachcol(ranks), eachcol(cuts))

Base.length(p::NominalScores) = length(p.ranks)
DomainType(::NominalScores) = OneDimContinuousDomain()
domdims(::NominalScores) = 0
ScoreType(::NominalScores) = VectorScore()
num_scores(p::NominalScores, i) = length(p.ranks[i])

function _prepare_predictor(p::NominalScores, i)
    ranks, cuts = p.ranks[i], p.cut_points[i]
    (z::Real) -> SVector{length(ranks)}(ranks .* (z .+ cuts))
end

(p::NominalScores)(i, z) = _prepare_predictor(p, i)(z)
item_params(p::NominalScores, i) = (; ranks = p.ranks[i], cut_points = p.cut_points[i])

subset(p::NominalScores, idxs) = NominalScores(copy.(p.ranks[idxs]), copy.(p.cut_points[idxs]))
@views subset_view(p::NominalScores, idxs) = NominalScores(p.ranks[idxs], p.cut_points[idxs])

function convert_parameter_type(T::Type, p::NominalScores)
    NominalScores([T.(r) for r in p.ranks], [T.(d) for d in p.cut_points])
end

"""
    NominalItemBank(ranks, discriminations, cut_points)

Apply [`LinearProjection`](@ref), [`NominalScores`](@ref) and [`Softmax`](@ref)
in that order. A vector of discriminations selects scalar abilities. A matrix
selects vector abilities, with one column per item.

### References:

 * [*Estimating item parameters and latent ability when responses are scored in two or more nominal categories*,
    Bock, D. R., (1972).
    Psychometrika.
   ](https://doi.org/10.1007/BF02291411)
"""
const NominalItemBank{R, C, A} =
    ResponseItemBank{Softmax, ComposedPredictor{NominalScores{R, C}, LinearProjection{A}}}

function NominalItemBank(ranks, discriminations, cut_points)
    scores = NominalScores(ranks, cut_points)
    ResponseItemBank(Softmax(), ComposedPredictor(scores, LinearProjection(discriminations)))
end

# Keep the nominal model's parameter names on the linear composition.
function item_params(p::ComposedPredictor{<:NominalScores, <:LinearProjection}, i)
    (; ranks = p.outer.ranks[i], discrimination = _item_weight(p.inner.weights, i),
        cut_points = p.outer.cut_points[i])
end

function Base.getproperty(bank::NominalItemBank, name::Symbol)
    name === :discriminations && return bank.predictor.inner.weights
    name === :ranks && return bank.predictor.outer.ranks
    name === :cut_points && return bank.predictor.outer.cut_points
    getfield(bank, name)
end

Base.propertynames(::NominalItemBank, private::Bool = false) =
    (:response_function, :predictor, :ranks, :discriminations, :cut_points)

"""
    GPCMItemBank(steps)
    GPCMItemBank(; thresholds, discriminations)
    GPCMItemBank(discriminations, cut_points)

Build the generalized partial credit model from a [`Thresholds`](@ref)
predictor, optionally composed with a scalar score. This is shorthand for
`ResponseItemBank(Softmax(), ComposedPredictor(CumulativeScores(), steps))`.
The keyword form uses the same score-scale thresholds and linear projection
as [`GRMItemBank`](@ref), allowing the steps to occur in any order.

The two-argument constructor retains the original [`NominalItemBank`](@ref)
parameterization with one cut point per **category**. Convert such a bank
with `Thresholds(bank)` to obtain one threshold per **step**.

### References:

 * [*A Generalized Partial Credit Model: Application of an EM Algorithm*,
    Muraki, E., (1992).
    Applied Psychological Measurement.
   ](https://doi.org/10.1177/014662169201600206)
 * [*A Generalized Partial Credit Model*,
    Muraki, E. (1997).
    In Handbook of Modern Item Response Theory.
   ](https://doi.org/10.1007/978-1-4757-2691-6_9)
"""
GPCMItemBank(steps::StepPredictor) =
    ResponseItemBank(Softmax(), ComposedPredictor(CumulativeScores(), steps))

GPCMItemBank(; thresholds, discriminations) =
    GPCMItemBank(_linear_steps(thresholds, discriminations))

function GPCMItemBank(discriminations, cut_points::AbstractVector)
    NominalItemBank([1:length(cuts) for cuts in cut_points], discriminations, cut_points)
end

GPCMItemBank(discriminations, cut_points::AbstractMatrix) =
    GPCMItemBank(discriminations, eachcol(cut_points))

function Thresholds(bank::NominalItemBank)
    steps = map(bank.ranks, bank.cut_points) do ranks, cuts
        ranks == 1:length(cuts) ||
            throw(ArgumentError("GPCM conversion requires consecutive ranks starting at 1"))
        # Adjacent logit differences are z + (k+1)d[k+1] - k*d[k].
        [k * cuts[k] - (k + 1) * cuts[k + 1] for k in 1:(length(cuts) - 1)]
    end
    Thresholds(steps)
end

const ScalarNominalBank = Union{ResponseItemBank{Softmax, <:NominalScores},
    NominalItemBank{<:Any, <:Any, <:AbstractVector}}

# At either limit the categories with the extreme slope survive. For ties
# their finite intercepts still determine their relative probabilities.
function _nominal_endpoint(ir::ItemResponse{<:ScalarNominalBank}, upper)
    p = ir.item_bank.predictor
    i = ir.index
    scores, a = p isa NominalScores ? (p, 1) : (p.outer, p.inner.weights[i])
    ranks = scores.ranks[i]
    offsets = scores(i, zero(a))
    iszero(a) && return response_probabilities(Softmax(), offsets)
    extreme = upper == (a > 0) ? maximum(ranks) : minimum(ranks)
    logits = map(SVector{length(ranks)}(ranks), offsets) do r, b
        r == extreme ? float(b) : oftype(float(b), -Inf)
    end
    response_probabilities(Softmax(), logits)
end

minabilresp(ir::ItemResponse{<:ScalarNominalBank}) = _nominal_endpoint(ir, false)
maxabilresp(ir::ItemResponse{<:ScalarNominalBank}) = _nominal_endpoint(ir, true)
