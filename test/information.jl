using Test, FittedItemBanks
using FittedItemBanks: predictor_value_and_derivative, gauss_kern
using Distributions: Logistic, Normal, Uniform
using BSplines: BSplineBasis
using LinearAlgebra: eigmin, Symmetric, SymTridiagonal, Diagonal
import DifferentiationInterface as DI
import ForwardDiff

function check_information(bank, θ; i = 1)
    ir = ItemResponse(bank, i)
    info = expected_item_information(ir, θ)
    # Differentiate the entire bank independently of its component methods.
    f = log_resp_vec(ir)
    J = θ isa Number ? ForwardDiff.derivative(f, θ) : ForwardDiff.jacobian(f, θ)
    @test info ≈ J' * (resp_vec(ir, θ) .* J)
    # Independent second-order definition, with the weights held fixed.
    observed = [observed_item_information(ir, y, θ) for y in responses(ir)]
    @test info ≈ sum(resp_vec(ir, θ) .* observed)
    if θ isa Number
        @test info isa Real
        @test info >= 0
    else
        @test size(info) == (length(θ), length(θ))
        @test info ≈ info'
        @test eigmin(Symmetric(info)) >= -1e-12
    end
end

@testset "information on the score scale" begin
    @test response_information(BinaryCdf(Logistic(1.0, 2.0)), 1.0) ≈ 1 / 16
    @test response_information(BinaryCdf(Normal()), 0.0) ≈ 2 / π
    p = [0.2, 0.3, 0.5]
    info = response_information(Softmax(), log.(p))
    @test info isa Symmetric
    @test info ≈ Diagonal(p) - p * p'
    @test response_information(Softmax(), [0.0, -40.0])[1, 1] ≈ exp(-40)
    @test iszero(response_information(Softmax(), [0.0]))

    for r in (CumulativeCdf(Logistic()), CumulativeCdf(Normal()))
        for η in ([0.1], [1.2, 0.4, -0.5], [40.0, 0.0, -40.0])
            info = response_information(r, η)
            @test info isa SymTridiagonal
            logp = x -> FittedItemBanks.log_response_probabilities(r, x)
            B = ForwardDiff.jacobian(logp, η)
            @test info ≈ B' * (exp.(logp(η)) .* B)
        end
    end
end

@testset "fused and explicit pullbacks agree" begin
    for a in ([1.2], [1.2;;], [1.2; -0.5;;])
        θ = a isa Vector ? 0.2 : fill(0.2, size(a, 1))
        steps = ComposedPredictor(Thresholds([-0.5, 0.3, 1.0]), LinearProjection(a))
        for bank in (GRMItemBank(steps), GPCMItemBank(steps))
            η, J = predictor_value_and_derivative(bank.predictor, 1, θ)
            info = response_information(bank.response_function, η)
            @test expected_item_information(ItemResponse(bank, 1), θ) ≈ J' * (info * J)
        end
    end
end

@testset "binary information and asymptotes" begin
    for (a, θ) in (([1.2], 0.3), ([1.2;;], [0.3]), ([1.2; -0.5; 0.7;;], [0.3, 0.1, -0.2]))
        b = [0.1]
        bank = ItemBank2PL(b, a)
        ir = ItemResponse(bank, 1)
        slope = θ isa Number ? only(a) : vec(a)
        q, p = resp_vec(ir, θ)
        expected = (p * q) * (slope * slope')
        @test expected_item_information(ir, θ) ≈ expected
        for y in (false, true)
            @test observed_item_information(ir, y, θ) ≈ expected
        end
        check_information(bank, θ)
        wrapped = ItemBank4PL(b, a, 0.2, [0.1])
        q4, p4 = resp_vec(ItemResponse(wrapped, 1), θ)
        expected4 = (0.7 * p * q)^2 / (p4 * q4) * (slope * slope')
        @test expected_item_information(ItemResponse(wrapped, 1), θ) ≈ expected4
        @test expected_item_information(ItemResponse(LogItemBank(wrapped), 1), θ) ≈ expected4
        check_information(wrapped, θ)
    end
    check_information(ItemBank3PL([0.0], [1.25], 0.2), -0.4)
    check_information(CdfItemBank(Logistic(0.3, 1.7), SlopeIntercept([0.1], [1.4])), 0.2)
    check_information(CdfItemBank(Normal(), SlopeIntercept([0.1], [1.4; 0.6;;])), [0.2, 0.3])
    single = CdfItemBank(Logistic(0f0, 1f0), LinearProjection(Float32[1, 2]))
    @test expected_item_information(ItemResponse(GuessAndSlipItemBank(single), 2), 0f0) === 1f0
    # Apply the floating-point weight before taking the outer product of integer slopes.
    large = ItemBank2PL([0.0], Int32[100_000;;])
    @test expected_item_information(ItemResponse(large, 1), [0.0]) ≈ [2.5e9;;]
end

@testset "nonlinear predictors and composition" begin
    poly = MonotonicPolynomial([0.1], [[1.0, 0.0, 0.2]])
    poly.bs[1][1] = 1.3
    spline = BSplinePredictor([BSplineBasis(4, [-1.0, 0.0, 1.0])],
        [[-1.0, -0.75, 0.25, 1.0, 1.2]])
    projection = LinearProjection([1.0; -0.5;;])
    for curve in (poly, spline)
        for x in (-1.5, 0.4, 1.5)
            z, d = predictor_value_and_derivative(curve, 1, x)
            @test z ≈ curve(1, x)
            @test d ≈ ForwardDiff.derivative(t -> curve(1, t), x)
        end
        predictor = ComposedPredictor(curve, projection)
        bank = CdfItemBank(Logistic(), predictor)
        θ = [0.1, -0.2]
        check_information(bank, θ)
        info = expected_item_information_factor(ItemResponse(bank, 1), θ)
        @test info.direction == vec(projection.weights)
        @test parent(info.direction) === projection.weights
    end
end

@testset "categorical information" begin
    for (a, θ) in (([1.3], 0.4), ([1.3; -0.7;;], [0.4, -0.2]))
        steps = ComposedPredictor(Thresholds([-0.5, 0.3]), LinearProjection(a))
        check_information(GRMItemBank(steps), θ)
        check_information(GRMItemBank(steps; distribution = Normal()), θ)
        check_information(GPCMItemBank(steps), θ)
        check_information(NominalItemBank(; ranks = [[1.0, -1.0, 0.2]],
            cut_points = [[0.1, 0.3, -0.5]], discriminations = a), θ)
    end
    # A two-category graded response model with one threshold is a binary logit.
    ir = ItemResponse(GRMItemBank(Thresholds([0.5])), 1)
    @test expected_item_information(ir, 0.5) ≈ 0.25
    single = FittedItemBanks.convert_parameter_type(Float32, ir.item_bank)
    @test expected_item_information(ItemResponse(single, 1), 0.5f0) isa Float32
end

# Unlike a projection, these logits can give full-rank information for one item.
struct IndependentLogits end
FittedItemBanks.ScoreType(::IndependentLogits) = VectorScore()
FittedItemBanks.DomainType(::IndependentLogits) = VectorContinuousDomain()
FittedItemBanks.domdims(::IndependentLogits) = 2
FittedItemBanks.num_scores(::IndependentLogits, i) = 3
Base.length(::IndependentLogits) = 1
(::IndependentLogits)(i, θ) = [zero(eltype(θ)), θ[1], θ[2]]

function information_update_allocations(A, info)
    add_information!(A, info)
    @allocated add_information!(A, info)
end

@testset "in-place information accumulation" begin
    θ = [1.0, 0.0]
    weights = [1.0; -2.0;;]
    curve = MonotonicPolynomial([-2.0], [[1.0, 0.0, 1.0]])
    predictor = ComposedPredictor(curve, LinearProjection(weights))
    ir = ItemResponse(CdfItemBank(Logistic(), predictor), 1)
    factor = expected_item_information_factor(ir, θ)
    independent = ItemResponse(ResponseItemBank(Softmax(), IndependentLogits()), 1)
    dense = expected_item_information_factor(independent, θ)
    expected = expected_item_information(ir, θ, AutomaticOnly())
    initial = [2.0 0.5; -0.5 3.0]
    A = copy(initial)
    @test (@inferred add_information!(A, factor)) === A
    @test A ≈ initial + expected
    @test (@inferred add_information!(A, dense)) === A
    @test A ≈ initial + expected + expected_item_information(independent, θ)
    @test add_information!(A, zero(factor)) === A
    @test add_information!(A, factor) ≈ initial + 2expected + dense
    @test weights == [1.0; -2.0;;]
    @test information_update_allocations(zeros(2, 2), factor) == 0
    @test information_update_allocations(zeros(2, 2), dense) == 0

    # Noncontiguous destinations, mixed element types and integer slopes.
    storage = zeros(4, 4)
    block = @view storage[1:2:4, 1:2:4]
    large = RankOneInformation(0.25, Int32[100_000, -100_000])
    @test add_information!(block, large) === block
    @test block == [2.5e9 -2.5e9; -2.5e9 2.5e9]
    @test add_information!(block, ones(Float32, 2, 2)) == Matrix(large) .+ 1
    @test iszero(storage[2:2:4, :]) && iszero(storage[:, 2:2:4])

    # Reject singleton axes that broadcasting would otherwise expand.
    for (dest, info) in ((zeros(2, 2), RankOneInformation(0.0, [1.0])),
            (zeros(2, 3), factor), (zeros(2, 2), ones(2, 1)),
            (zeros(2, 3), ones(2, 3)))
        @test_throws DimensionMismatch add_information!(dest, info)
        @test iszero(dest)
    end
end

@testset "automatic differentiation fallbacks" begin
    bank = ResponseItemBank(Softmax(), IndependentLogits())
    @test expected_item_information(ItemResponse(bank, 1), zeros(2)) ≈ [2 -1; -1 2] / 9
    for strategy in (PreferAnalytical(), AutomaticOnly(), ComponentwiseAutomatic())
        factor = expected_item_information_factor(ItemResponse(bank, 1), zeros(2); strategy)
        @test factor isa AbstractMatrix
        @test factor ≈ [2 -1; -1 2] / 9
    end
    check_information(bank, [0.3, -0.1])
    quadratic = (i, θ) -> sum(abs2, θ)
    @test predictor_value_and_derivative(quadratic, 1, [1.0, 2.0]) == (5.0, [2.0, 4.0])
    @test predictor_value_and_derivative((i, θ) -> θ^3, 1, 2.0) == (8.0, 12.0)
    points = DichotomousPointsItemBank([-1.0, 1.0], [0.1; 0.9;;])
    smooth = DichotomousSmoothedItemBank(points, KernelSmoother(gauss_kern, [0.7]))
    check_information(smooth, 0.25)
end

@testset "tails and zero-probability categories" begin
    for θ in (-40.0, 40.0)
        ir = ItemResponse(ItemBank2PL([0.0], [1.0]), 1)
        @test expected_item_information(ir, θ) ≈ exp(-40)
    end
    for bank in (ItemBank4PL([0.0], [1.0], 1.0, 0.0),
            ItemBank4PL([0.0], [1.0], 0.0, 1.0),
            ItemBank4PL([0.0], [1.0], 0.25, 0.75))
        ir = ItemResponse(bank, 1)
        @test iszero(expected_item_information(ir, 0.2))
        @test iszero(expected_item_information(ir, 0.2, DI.AutoForwardDiff()))
    end
    for bank in (ItemBank3PL([0.0], [1.0], 0.2),
            CdfItemBank(Normal(), LinearProjection([1.0])),
            GRMItemBank(Thresholds([-0.2, 0.5])), GPCMItemBank(Thresholds([-0.2, 0.5])))
        for θ in (-1000.0, 1000.0)
            @test iszero(expected_item_information(ItemResponse(bank, 1), θ))
        end
    end
end

# A backend that records which component DI is asked to differentiate.
struct RecordingBackend
    inputs::Vector{Any}
end
function DI.value_and_derivative(f, backend::RecordingBackend, x)
    push!(backend.inputs, x)
    DI.value_and_derivative(f, DI.AutoForwardDiff(), x)
end
function DI.value_and_jacobian(f, backend::RecordingBackend, x)
    push!(backend.inputs, x)
    DI.value_and_jacobian(f, DI.AutoForwardDiff(), x)
end
function DI.value_and_gradient(f, backend::RecordingBackend, x)
    push!(backend.inputs, x)
    DI.value_and_gradient(f, DI.AutoForwardDiff(), x)
end

struct CubicScore end
(::CubicScore)(i, x) = x^3
Base.length(::CubicScore) = 1
FittedItemBanks.DomainType(::CubicScore) = OneDimContinuousDomain()

@testset "rank-one information through a fixed projection" begin
    a = [1.0; -2.0;;]
    θ = [1.0, 0.0]
    projection = LinearProjection(a)
    curve = MonotonicPolynomial([-2.0], [[1.0, 0.0, 1.0]])
    predictor = ComposedPredictor(curve, projection)
    ir = ItemResponse(CdfItemBank(Logistic(), predictor), 1)
    info = @inferred expected_item_information_factor(ir, θ)
    @test info isa RankOneInformation
    @test info.weight == 4.0
    @test info.direction == [1.0, -2.0]
    @test Matrix(info) == [4.0 -8.0; -8.0 16.0]
    @test Matrix(RankOneInformation(0.25, Int32[100_000])) == [2.5e9;;]
    other = expected_item_information_factor(ir, zeros(2))
    @test other.direction === info.direction
    @test other.weight != info.weight

    # Keep the direction even when a curve has zero derivative. Only the
    # custom curve requires AD, unless the strategy requests more.
    nested = ComposedPredictor(CubicScore(), predictor)
    ir = ItemResponse(CdfItemBank(Logistic(), nested), 1)
    backend = RecordingBackend(Any[])
    flat = expected_item_information_factor(ir, θ, backend)
    @test flat.direction === info.direction
    @test iszero(flat.weight)
    @test backend.inputs == [0.0]
    @test_throws ArgumentError expected_item_information_factor(ir, θ, AnalyticalOnly())
    empty!(backend.inputs)
    x = [0.5, 0.0]
    parts = expected_item_information_factor(ir, x, ComponentwiseAutomatic(), backend)
    @test backend.inputs == Any[x, projection(1, x), predictor(1, x), nested(1, x)]
    @test parts.direction == info.direction
    empty!(backend.inputs)
    whole = expected_item_information_factor(ir, x, backend; strategy = AutomaticOnly())
    @test backend.inputs == [x]
    @test whole isa Matrix
    @test Matrix(parts) ≈ whole
    @test Matrix(expected_item_information_factor(ir, x)) ≈ whole
end

struct CustomLogit <: FittedItemBanks.AbstractResponseFunction end
FittedItemBanks.log_response_probabilities(::CustomLogit, η) =
    FittedItemBanks.log_response_probabilities(BinaryCdf(Logistic()), η)

struct CustomSoftmax <: FittedItemBanks.AbstractResponseFunction end
FittedItemBanks.log_response_probabilities(::CustomSoftmax, η) =
    FittedItemBanks.log_response_probabilities(Softmax(), η)

struct AnalyticalLogit <: FittedItemBanks.AbstractResponseFunction end
FittedItemBanks.response_information(::AnalyticalLogit, η, backend) =
    response_information(BinaryCdf(Logistic()), η, backend)

@testset "backend selection follows the composition" begin
    @test Base.get_extension(FittedItemBanks, :ForwardDiffExt) !== nothing
    backend = RecordingBackend(Any[])
    θ = 0.25
    projection = LinearProjection([2.0])
    cubic = ComposedPredictor(CubicScore(), projection)
    for (predictor, inputs) in ((projection, Any[]), (cubic, Any[2θ]))
        reference = CdfItemBank(Logistic(), predictor)
        expected = expected_item_information(ItemResponse(reference, 1), θ)
        for link in (BinaryCdf(Logistic()), AnalyticalLogit(), CustomLogit())
            empty!(backend.inputs)
            ir = ItemResponse(ResponseItemBank(link, predictor), 1)
            @test expected_item_information(ir, θ, backend) ≈ expected
            @test backend.inputs == (link isa CustomLogit ? [inputs; predictor(1, θ)] : inputs)
        end
    end

    # A vector-valued custom response consumes scores, independently of
    # whether the predictor takes a scalar or a vector of abilities.
    for a in ([2.0], [1.0; -0.3;;])
        x = a isa Vector ? θ : [θ, -θ]
        steps = ComposedPredictor(Thresholds([-0.5, 0.1, 0.7]), LinearProjection(a))
        scores = ComposedPredictor(CumulativeScores(), steps)
        ir = ItemResponse(ResponseItemBank(CustomSoftmax(), scores), 1)
        reference = ItemResponse(ResponseItemBank(Softmax(), scores), 1)
        empty!(backend.inputs)
        @test expected_item_information(ir, x, backend) ≈ expected_item_information(reference, x)
        @test backend.inputs == [scores(1, x)]
        # Adding the same shift to every logit gives no information.
        shifted = ItemResponse(ResponseItemBank(CustomSoftmax(), steps), 1)
        @test all(abs.(expected_item_information(shifted, x)) .< 1e-14)
    end

    empty!(backend.inputs)
    ir = ItemResponse(LogItemBank(GuessAndSlipItemBank(CdfItemBank(Logistic(), cubic);
        guesses = 0.2)), 1)
    @test expected_item_information(ir, θ, backend) ≈ expected_item_information(ir, θ)
    @test backend.inputs == [2θ]
    @test observed_item_information(ir, true, θ, DI.AutoForwardDiff()) ≈
          observed_item_information(ir, true, θ)
end

@testset "expected information strategies" begin
    backend = RecordingBackend(Any[])
    θ = 0.25
    projection = LinearProjection([2.0])
    cubic = ComposedPredictor(CubicScore(), projection)
    link = BinaryCdf(Logistic())
    for (p, r, missing_inputs) in (
            (projection, link, Any[]),
            (projection, CustomLogit(), [2θ]),
            (cubic, link, [2θ]),
            (cubic, CustomLogit(), [2θ, (2θ)^3]))
        ir = ItemResponse(ResponseItemBank(r, p), 1)
        reference = expected_item_information(ir, θ)
        empty!(backend.inputs)
        @test expected_item_information(ir, θ, backend; strategy = PreferAnalytical()) ≈ reference
        @test backend.inputs == missing_inputs

        empty!(backend.inputs)
        if isempty(missing_inputs)
            @test expected_item_information(ir, θ, backend; strategy = AnalyticalOnly()) ≈ reference
        else
            @test_throws ArgumentError expected_item_information(ir, θ, backend;
                strategy = AnalyticalOnly())
        end
        @test isempty(backend.inputs)

        @test expected_item_information(ir, θ, backend; strategy = AutomaticOnly()) ≈ reference
        @test backend.inputs == [θ]
        empty!(backend.inputs)
        @test expected_item_information(ir, θ, backend; strategy = ComponentwiseAutomatic()) ≈ reference
        @test backend.inputs == (p === projection ? [θ, 2θ] : [θ, 2θ, (2θ)^3])
    end

    # Whole-bank AD sees only ability. Componentwise AD sees the projection,
    # threshold subtraction, cumulative summation and softmax in that order.
    x = [0.2, -0.5]
    bank = GPCMItemBank(; thresholds = [-0.5, 0.1, 0.7], discriminations = [1.2; -0.3;;])
    ir = ItemResponse(bank, 1)
    reference = expected_item_information(ir, x)
    empty!(backend.inputs)
    @test expected_item_information(ir, x, AnalyticalOnly(), backend) ≈ reference
    @test isempty(backend.inputs)
    @test expected_item_information(ir, x, AutomaticOnly(), backend) ≈ reference
    @test backend.inputs == [x]
    empty!(backend.inputs)
    @test expected_item_information(ir, x, ComponentwiseAutomatic(), backend) ≈ reference
    p = bank.predictor
    @test backend.inputs == Any[x, p.inner.inner(1, x), p.inner(1, x), p(1, x)]

    # A logarithmic wrapper preserves log probabilities. The guess/slip
    # transformation has its own Jacobian with respect to the inner log pair.
    base = ItemBank2PL([0.1], [1.2; -0.3;;])
    wrapped = LogItemBank(GuessAndSlipItemBank(base; guesses = 0.2, slips = 0.1))
    ir = ItemResponse(wrapped, 1)
    reference = expected_item_information(ir, x, AnalyticalOnly())
    empty!(backend.inputs)
    @test expected_item_information(ir, x, AutomaticOnly(), backend) ≈ reference
    @test backend.inputs == [x]
    empty!(backend.inputs)
    @test expected_item_information(ir, x, ComponentwiseAutomatic(), backend) ≈ reference
    @test backend.inputs == Any[x, base.predictor(1, x), log_resp_vec(ItemResponse(base, 1), x)]

    # A smoothed grid has no predictor/response decomposition.
    points = DichotomousPointsItemBank([-1.0, 1.0], [0.1; 0.9;;])
    smooth = DichotomousSmoothedItemBank(points, KernelSmoother(gauss_kern, [0.7]))
    ir = ItemResponse(smooth, 1)
    empty!(backend.inputs)
    @test_throws ArgumentError expected_item_information(ir, θ, AnalyticalOnly(), backend)
    @test isempty(backend.inputs)
    for strategy in (PreferAnalytical(), AutomaticOnly(), ComponentwiseAutomatic())
        empty!(backend.inputs)
        @test expected_item_information(ir, θ, backend; strategy) ≈ expected_item_information(ir, θ)
        @test backend.inputs == [θ]
    end
end

@testset "strategy agreement with the default backend" begin
    curve = MonotonicPolynomial([0.1], [[1.0, 0.0, 0.2]])
    for (a, θ) in (([1.2], 0.3), ([1.2; -0.5; 0.7;;], [0.3, 0.1, -0.2]))
        for bank in (CdfItemBank(Normal(), ComposedPredictor(curve, LinearProjection(a))),
                GRMItemBank(; thresholds = [-0.7, 0.2], discriminations = a),
                NominalItemBank(; ranks = [[1.0, -1.0, 0.2]],
                    cut_points = [[0.1, 0.3, -0.5]], discriminations = a),
                ItemBank4PL([0.1], a, 0.2, 0.1), ItemBank4PL([0.1], a, 1.0, 0.0))
            ir = ItemResponse(bank, 1)
            reference = expected_item_information(ir, θ)
            for strategy in (PreferAnalytical(), AnalyticalOnly(), AutomaticOnly(),
                    ComponentwiseAutomatic())
                @test expected_item_information(ir, θ; strategy) ≈ reference
                factor = expected_item_information_factor(ir, θ; strategy)
                if θ isa Number
                    @test factor ≈ reference
                elseif strategy isa AutomaticOnly
                    @test factor isa Matrix
                    @test factor ≈ reference
                else
                    @test factor isa RankOneInformation
                    @test Matrix(factor) ≈ reference
                    @test factor.direction == vec(a)
                end
            end
        end
    end
end

@testset "rank variance for shared scalar scores" begin
    thresholds = [-0.5, 0.3, 0.8]
    ranks = [-1.0, 0.2, 0.2, 1.7]
    cuts = [0.1, 0.3, -0.5, 0.7]
    curve = MonotonicPolynomial([0.1], [[1.0, 0.0, 0.2]])
    for (a, θ) in (([1.2], 0.3), ([1.2;;], [0.3]), ([1.2; -0.5; 0.7;;], [0.3, 0.1, -0.2]))
        projection = LinearProjection(a)
        inner = ComposedPredictor(curve, projection)
        z = projection(1, θ)
        gradient = (1 + 0.6z^2) * (θ isa Number ? only(a) : vec(a))
        gpcm = GPCMItemBank(ComposedPredictor(Thresholds(thresholds), inner))
        nominal = NominalItemBank(ComposedPredictor(NominalScores([ranks], [cuts]), inner))
        for (bank, r) in ((gpcm, 0:3), (nominal, ranks))
            ir = ItemResponse(bank, 1)
            p = resp_vec(ir, θ)
            variance = sum(p .* (r .- sum(p .* r)).^2)
            expected = variance * (gradient * gradient')
            if θ isa AbstractVector
                factor = expected_item_information_factor(ir, θ)
                @test factor.weight ≈ variance * (1 + 0.6z^2)^2
                @test factor.direction == vec(a)
            end
            for strategy in (PreferAnalytical(), AnalyticalOnly(), AutomaticOnly(),
                    ComponentwiseAutomatic())
                @test expected_item_information(ir, θ; strategy) ≈ expected
            end
        end
    end

    # Direct scalar input, per-item ranks, and exactly constant probabilities.
    steps = ItemResponse(GPCMItemBank(Thresholds(Float32[0, 0])), 1)
    @test expected_item_information(steps, 0f0) isa Float32
    @test expected_item_information(steps, 0f0) ≈ 2f0 / 3
    scores = NominalScores([ranks, fill(0.7, 4)], [cuts, cuts])
    @test iszero(expected_item_information(ItemResponse(NominalItemBank(scores), 2), 0.3))
    @test expected_item_information(ItemResponse(GPCMItemBank(Thresholds([0.0])), 1),
        40.0) ≈ exp(-40)

    # Only the custom inner score needs automatic differentiation.
    ir = ItemResponse(GPCMItemBank(ComposedPredictor(Thresholds(thresholds), CubicScore())), 1)
    backend = RecordingBackend(Any[])
    @test expected_item_information(ir, 0.4, backend) ≈
          expected_item_information(ir, 0.4, AutomaticOnly())
    @test backend.inputs == [0.4]
    @test_throws ArgumentError expected_item_information(ir, 0.4, AnalyticalOnly())
end

# A Boolean link with no distribution field. Its logit difference is 2η.
struct BinarySoftmax <: FittedItemBanks.AbstractResponseFunction end
FittedItemBanks.ResponseType(::BinarySoftmax) = BooleanResponse()
FittedItemBanks.log_response_probabilities(::BinarySoftmax, η) =
    FittedItemBanks.log_response_probabilities(Softmax(), [-η, η])
FittedItemBanks.response_information(r::BinarySoftmax, η, backend) =
    4 * exp(sum(FittedItemBanks.log_response_probabilities(r, η)))

@testset "compositional guess/slip information" begin
    for (a, θ) in (([1.2], 0.3), ([1.2; -0.5; 0.7;;], [0.3, 0.1, -0.2]))
        base = ItemBank2PL([0.1], a)
        for bank in (LogItemBank(base), GuessAndSlipItemBank(base; guesses = 0.15, slips = 0.05),
                ResponseItemBank(BinarySoftmax(), LinearProjection(a)))
            inner = ItemResponse(bank, 1)
            ir = ItemResponse(GuessAndSlipItemBank(bank; guesses = [0.2], slips = 0.1), 1)
            p = exp.(log_resp_vec(inner, θ))
            P = [0.1, 0.2] .+ 0.7 .* p
            expected = 0.7^2 * prod(p) / prod(P) * expected_item_information(inner, θ)
            if θ isa AbstractVector
                factor = expected_item_information_factor(ir, θ)
                @test factor.direction == vec(a)
                @test Matrix(factor) ≈ expected
            end
            for strategy in (PreferAnalytical(), AnalyticalOnly(), AutomaticOnly(),
                    ComponentwiseAutomatic())
                @test expected_item_information(ir, θ; strategy) ≈ expected
            end
        end
        # A constant outer response has zero information of the correct shape.
        constant = ItemResponse(GuessAndSlipItemBank(LogItemBank(base);
            guesses = 0.25, slips = 0.75), 1)
        @test expected_item_information(constant, θ, AnalyticalOnly()) ==
              zero(expected_item_information(ItemResponse(base, 1), θ))
        if θ isa AbstractVector
            factor = @inferred expected_item_information_factor(constant, θ, AnalyticalOnly())
            @test factor.direction == vec(a)
            @test iszero(factor.weight)
        end
    end

    # An opaque bank needs only one AD call on its own evaluator. A constant
    # wrapper bypasses that call entirely, even under AnalyticalOnly.
    points = DichotomousPointsItemBank([-1.0, 1.0], [0.1; 0.9;;])
    smooth = DichotomousSmoothedItemBank(points, KernelSmoother(gauss_kern, [0.7]))
    backend = RecordingBackend(Any[])
    wrapped = ItemResponse(GuessAndSlipItemBank(smooth; guesses = 0.2), 1)
    @test expected_item_information(wrapped, 0.4, backend) ≈
          expected_item_information(wrapped, 0.4, AutomaticOnly())
    @test backend.inputs == [0.4]
    @test_throws ArgumentError expected_item_information(wrapped, 0.4, AnalyticalOnly())
    constant = ItemResponse(GuessAndSlipItemBank(smooth; slips = 1.0), 1)
    @test iszero(expected_item_information(constant, 0.4, AnalyticalOnly()))

    # Sequential subtraction gives a negative scale for this constant 4PL.
    decimal = ItemResponse(ItemBank4PL([0.0], [1.0], 0.8, 0.2), 1)
    @test log_resp_vec(decimal, 0.4) ≈ log.([0.2, 0.8])
    for strategy in (PreferAnalytical(), AnalyticalOnly(), AutomaticOnly(), ComponentwiseAutomatic())
        @test iszero(expected_item_information(decimal, 0.4; strategy))
    end

    # Identity, long tails, and exactly impossible outcomes.
    base = ItemBank2PL([0.0], [1.0])
    identity_ir = ItemResponse(GuessAndSlipItemBank(base; guesses = 0.0, slips = 0.0), 1)
    @test expected_item_information(identity_ir, 0.3) ===
          expected_item_information(ItemResponse(base, 1), 0.3)
    for (g, s, θ) in ((0.2, 0.0, 40.0), (0.0, 0.2, -40.0))
        ir = ItemResponse(GuessAndSlipItemBank(base; guesses = g, slips = s), 1)
        @test expected_item_information(ir, θ) ≈ 0.8 * exp(-40)
        @test iszero(expected_item_information(ir, 25θ))
    end
    bounded = CdfItemBank(Uniform(-1.0, 1.0), LinearProjection([1.0]))
    ir = ItemResponse(GuessAndSlipItemBank(bounded; guesses = 0.2), 1)
    @test iszero(expected_item_information(ir, -2.0, AnalyticalOnly()))
    @test iszero(expected_item_information(ir, 2.0, AnalyticalOnly()))
end
