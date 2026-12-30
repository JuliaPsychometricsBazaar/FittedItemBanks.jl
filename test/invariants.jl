using Test
using FittedItemBanks
using FittedItemBanks: Normal, Logistic, VectorOfVectors, gauss_kern, uni_kern,
                       quad_kern
using BSplines

const BankTests = Base.get_extension(FittedItemBanks, :TestExt)

function test_model_description(bank)
    description = model_description(bank)
    @test !isempty(description)
    @test !isempty(model_description(bank; format = :short))
    @test occursin(r"^[a-z0-9]+(_[a-z0-9]+)*$", model_description(bank; format = :slug))
    @test startswith(sprint(FittedItemBanks.power_summary, bank), description)
end

@testset "item bank invariants" begin
    @test BankTests !== nothing
    scalar_points = [-1000.0, -40.0, -0.7, 0.0, 0.9, 40.0, 1000.0]
    vector_points = [[x, -0.3x] for x in scalar_points]
    difficulties = [-0.4, 0.8]
    slopes = [0.7, 1.3]
    mirt_slopes = [0.7 1.3; -0.2 0.4]
    guesses, slips = [0.0, 0.2], [0.1, 0.0]
    # All concrete continuous types, plus constructor/wrapper combinations whose
    # dispatch and numerical behavior differ. Keep item parameters asymmetric.
    fixtures = []
    for distribution in (Logistic(), Normal())
        transfer = CdfItemBank(distribution; difficulties = difficulties, discriminations = slopes)
        mirt = CdfItemBank(distribution; difficulties = difficulties, discriminations = mirt_slopes)
        for (name, bank, points) in (
                ("transfer", transfer, scalar_points),
                ("slope-intercept transfer", reparameterize(SlopeIntercept, transfer), scalar_points),
                ("MIRT", mirt, vector_points),
                ("slope-intercept MIRT", reparameterize(SlopeIntercept, mirt), vector_points))
            push!(fixtures, ("$(typeof(distribution)) $name", bank, points, true))
            push!(fixtures, ("$(typeof(distribution)) guess/slip $name",
                GuessAndSlipItemBank(bank; guesses, slips), points, true))
        end
    end
    base = ItemBank2PL(difficulties, slopes)
    push!(fixtures, ("logarithmic 2PL", LogItemBank(base), scalar_points, true))
    for (name, bank) in (
            ("2PL", base),
            ("3PL", ItemBank3PL(difficulties, slopes, guesses)),
            ("4PL", ItemBank4PL(difficulties, slopes, guesses, slips)),
            ("fixed guess", GuessAndSlipItemBank(base; guesses = 0.2)),
            ("fixed slip", GuessAndSlipItemBank(base; slips = 0.1)),
            ("slip", GuessAndSlipItemBank(base; slips)),
            ("zero guess/slip", GuessAndSlipItemBank(base; guesses = zeros(2), slips = zeros(2))),
            ("certain true", GuessAndSlipItemBank(base; guesses = 1.0)),
            ("certain false", GuessAndSlipItemBank(base; slips = 1.0)))
        push!(fixtures, (name, bank, scalar_points, !(name in ("certain true", "certain false"))))
    end
    for (name, bank) in (
            ("MIRT 2PL", ItemBank2PL(difficulties, mirt_slopes)),
            ("MIRT 3PL", ItemBank3PL(difficulties, mirt_slopes, guesses)),
            ("MIRT 4PL", ItemBank4PL(difficulties, mirt_slopes, guesses, slips)))
        push!(fixtures, (name, bank, vector_points, true))
    end
    cuts = [[-0.4, 0.6], [-0.8, 0.1, 0.9]]
    ranks = [[-1.0, 0.5], [0.0, 2.0, -0.7]]
    push!(fixtures, ("nominal", NominalItemBank(; ranks, discriminations = mirt_slopes, cut_points = cuts), vector_points, true))
    for (label, weights, points) in (("scalar", slopes, scalar_points),
            ("MIRT", mirt_slopes, vector_points))
        steps = ComposedPredictor(Thresholds(cuts), LinearProjection(weights))
        for dist in (Logistic(), Normal())
            grm = ResponseItemBank(CumulativeCdf(dist), steps)
            push!(fixtures, ("$label GRM $dist", grm, points, true))
        end
        push!(fixtures, ("$label GPCM", GPCMItemBank(steps), points, true))
    end
    push!(fixtures, ("scalar nominal", NominalItemBank(; ranks, discriminations = slopes, cut_points = cuts), scalar_points, true))
    push!(fixtures, ("one-row MIRT", ItemBank2PL(difficulties, reshape(slopes, 1, :)),
        [[x] for x in scalar_points], true))
    # Deterministic polynomial and spline logits, with more than one item.
    polynomial = CdfItemBank(Logistic(), MonotonicPolynomial(difficulties, [[0.7], [1.3]]))
    spline = CdfItemBank(Logistic(), BSplinePredictor([BSplineBasis(4, [-2.0, 2.0]) for _ in 1:2],
        VectorOfVectors([[-2.0, -0.5, 0.5, 2.0], [-1.0, 0.0, 1.0, 3.0]])))
    push!(fixtures, ("polynomial", polynomial, scalar_points, true))
    @test model_description(spline; format = :short) == "B-spline Logistic"
    @test model_description(spline; format = :slug) == "b_spline_logistic"
    push!(fixtures, ("B-spline", spline, scalar_points, true))

    @testset "parametric response inference" begin
        for (name, bank, points, _) in fixtures
            @testset "$name" begin
                ir = ItemResponse(bank, 1)
                θ = first(points)
                @test length(@inferred resp_vec(ir, θ)) == num_response_categories(ir)
                @test length(@inferred log_resp_vec(ir, θ)) == num_response_categories(ir)
            end
        end
    end

    shared = DichotomousPointsItemBank([-2.0, 0.0, 2.0], [0.0 0.1; 0.4 0.6; 1.0 0.9])
    with_logs = DichotomousPointsWithLogsItemBank(shared)
    multi = MultiGridDichotomousPointsItemBank(
        VectorOfVectors([[-2.0, 0.0, 2.0], [-3.0, -1.0, 1.0, 3.0]]),
        VectorOfVectors([[0.0, 0.4, 1.0], [0.1, 0.3, 0.7, 0.9]]))
    for (name, points_bank) in (("shared grid", shared), ("per-item grid", multi),
            ("cached logs", with_logs))
        @testset "$name" begin
            test_model_description(points_bank)
            BankTests.test_points_item_bank(points_bank)
        end
        push!(fixtures, ("$name nearest neighbor",
            DichotomousSmoothedItemBank(points_bank, NearestNeighborSmoother()),
            scalar_points, false))
        for (kernel_name, kernel) in (("Gaussian", gauss_kern), ("uniform", uni_kern), ("quadratic", quad_kern))
            # Compact kernels require a point within kernel support. Gaussian
            # kernels have positive mass at all finite abilities mathematically.
            points = kernel === gauss_kern ? scalar_points : [-0.7, 0.0, 0.9]
            push!(fixtures, ("$name $kernel_name smoother",
                DichotomousSmoothedItemBank(points_bank, KernelSmoother(kernel, [2.0, 2.0])),
                points, true))
        end
    end
    # Guard against silently omitting a new concrete item-bank family.
    # Specialized type aliases share the underlying bank family.
    concrete_types = Set(Base.typename(value).wrapper for name in names(FittedItemBanks; all=true)
        for value in (getfield(FittedItemBanks, name),)
        if value isa Union{DataType, UnionAll} && value <: AbstractItemBank && !isabstracttype(value))
    tested_types = Set(Base.typename(typeof(bank)).wrapper
        for bank in [shared, multi, with_logs, [fixture[2] for fixture in fixtures]...])
    @test concrete_types == tested_types
    for (name, bank, points, positive) in fixtures
        @testset "$name" begin
            test_model_description(bank)
            BankTests.test_item_bank(bank, points; strictly_positive=positive)
        end
    end
end
