using Test, FittedItemBanks
using FittedItemBanks: predictor_value_and_derivative, gauss_kern
using Distributions: Logistic, Normal
using BSplines: BSplineBasis
using LinearAlgebra: eigmin, Symmetric
import DifferentiationInterface as DI
import ForwardDiff

function check_information(bank, θ; i = 1)
    ir = ItemResponse(bank, i)
    info = expected_item_information(ir, θ)
    @test info ≈ expected_item_information(ir, θ, DI.AutoForwardDiff())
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
        check_information(CdfItemBank(Logistic(), predictor), [0.1, -0.2])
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

@testset "automatic differentiation fallbacks" begin
    bank = ResponseItemBank(Softmax(), IndependentLogits())
    @test expected_item_information(ItemResponse(bank, 1), zeros(2)) ≈ [2 -1; -1 2] / 9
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
