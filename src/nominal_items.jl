const CategoryParameters = AbstractVector{<:AbstractVector{<:Real}}

"""
    NominalPredictor(ranks, discriminations, cut_points)

Return one logit per category. For projected ability `z`, category `k` has
score `rank[k] * (z + cut_point[k])`. Each item occupies one column of
the discrimination matrix. A vector denotes a one-row matrix.
"""
struct NominalPredictor{R <: CategoryParameters, C <: CategoryParameters, A <: AbstractMatrix{<:Real}}
    ranks::R
    discriminations::A
    cut_points::C

    function NominalPredictor(ranks::R, a::A, cuts::C) where {
            R <: CategoryParameters, C <: CategoryParameters, A <: AbstractMatrix{<:Real}}
        length(ranks) == size(a, 2) == length(cuts) ||
            throw(DimensionMismatch("expected ranks, discriminations and cut points for each item"))
        for i in eachindex(ranks, cuts)
            length(ranks[i]) == length(cuts[i]) > 0 ||
                throw(DimensionMismatch("expected one rank and cut point per category for item $i"))
        end
        new{R, C, A}(ranks, a, cuts)
    end
end

NominalPredictor(ranks, a::AbstractVector, cuts) = NominalPredictor(ranks, reshape(a, 1, :), cuts)
NominalPredictor(ranks::AbstractMatrix, a::AbstractMatrix, cuts::AbstractMatrix) =
    NominalPredictor(eachcol(ranks), a, eachcol(cuts))

Base.length(p::NominalPredictor) = length(p.ranks)
DomainType(::NominalPredictor) = VectorContinuousDomain()
domdims(p::NominalPredictor) = size(p.discriminations, 1)
ScoreType(::NominalPredictor) = VectorScore()
num_scores(p::NominalPredictor, i) = length(p.ranks[i])

function _prepare_predictor(p::NominalPredictor, i)
    ranks, cuts = p.ranks[i], p.cut_points[i]
    a = @view p.discriminations[:, i]
    θ -> SVector{length(ranks)}(ranks .* (dot(a, θ) .+ cuts))
end

(p::NominalPredictor)(i, θ) = _prepare_predictor(p, i)(θ)

function item_params(p::NominalPredictor, i)
    (; ranks = p.ranks[i], discrimination = @view(p.discriminations[:, i]),
        cut_points = p.cut_points[i])
end

function subset(p::NominalPredictor, idxs)
    NominalPredictor(copy.(p.ranks[idxs]), p.discriminations[:, idxs], copy.(p.cut_points[idxs]))
end

@views function subset_view(p::NominalPredictor, idxs)
    NominalPredictor(p.ranks[idxs], p.discriminations[:, idxs], p.cut_points[idxs])
end

function convert_parameter_type(T::Type, p::NominalPredictor)
    NominalPredictor([T.(r) for r in p.ranks], T.(p.discriminations), [T.(d) for d in p.cut_points])
end

"""
    NominalItemBank(ranks, discriminations, cut_points)

Combine a [`NominalPredictor`](@ref) with [`Softmax`](@ref).

### References:

 * [*Estimating item parameters and latent ability when responses are scored in two or more nominal categories*,
    Bock, D. R., (1972).
    Psychometrika.
   ](https://doi.org/10.1007/BF02291411)
"""
const NominalItemBank{R, C, A} = ResponseItemBank{Softmax, NominalPredictor{R, C, A}}
NominalItemBank(ranks, a, cuts) = ResponseItemBank(Softmax(), NominalPredictor(ranks, a, cuts))

function Base.getproperty(bank::NominalItemBank, name::Symbol)
    name === :response_function || name === :predictor ? getfield(bank, name) :
        getproperty(getfield(bank, :predictor), name)
end

Base.propertynames(bank::NominalItemBank, private::Bool = false) =
    (:response_function, :predictor, propertynames(bank.predictor, private)...)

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

function item_response_category_uncertain(ir::ItemResponse{<:NominalItemBank}, resp_cat;
        reference_point, mass = default_mass)
    aks = ir.item_bank.ranks[ir.index]
    as = @view ir.item_bank.discriminations[:, ir.index]
    ds = ir.item_bank.cut_points[ir.index]
    c = log((num_response_categories(ir) - 1) * (1 - mass) / mass)
    at_ref = dot(as, reference_point)
    acc = Vector{IntervalUnion}(undef, length(as))
    for (d, a_d) in pairs(as)
        s_k = aks[resp_cat] * a_d
        b_k = aks[resp_cat] * (at_ref + ds[resp_cat])
        t_lo = -Inf
        t_hi = Inf
        ok = true
        for j in eachindex(aks)
            j == resp_cat && continue
            s_j = aks[j] * a_d
            diff_c = c - b_k + aks[j] * (at_ref + ds[j])
            if s_k > s_j
                t_lo = max(t_lo, diff_c / (s_k - s_j))
            elseif s_k < s_j
                t_hi = min(t_hi, diff_c / (s_k - s_j))
            elseif diff_c > 0
                ok = false
                break
            end
        end
        if ok && t_lo <= t_hi
            acc[d] = IntervalUnion((Interval(t_lo, t_hi),))
        else
            acc[d] = IntervalUnion(())
        end
    end
    return acc
end
