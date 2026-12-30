using Test
using FittedItemBanks
using FittedItemBanks: ULogarithmic, Normal, Logistic, VectorOfVectors,
                       gauss_kern, uni_kern, subset, subset_view, convert_parameter_type
using BSplines

@testset "response and metadata forwarding" begin
    difficulties, slopes = [-0.4, 0.8], [0.7, 1.3]
    mirt_slopes = [0.7 1.3; -0.2 0.4]
    guesses, slips = [0.1, 0.2], [0.2, 0.1]
    scalar_abilities = [-1.0, 0.3, 1.0]
    vector_abilities = [[x, -0.3x] for x in scalar_abilities]
    fixtures = []

    for distribution in (Logistic(), Normal())
        transfer = CdfItemBank(distribution; difficulties = difficulties, discriminations = slopes)
        mirt = CdfItemBank(distribution; difficulties = difficulties, discriminations = mirt_slopes)
        append!(fixtures, (
            ("transfer $(typeof(distribution))", transfer, scalar_abilities),
            ("slope-intercept transfer $(typeof(distribution))",
                reparameterize(SlopeIntercept, transfer), scalar_abilities),
            ("MIRT $(typeof(distribution))", mirt, vector_abilities),
            ("slope-intercept MIRT $(typeof(distribution))",
                reparameterize(SlopeIntercept, mirt), vector_abilities),
            ("guess/slip transfer $(typeof(distribution))",
                GuessAndSlipItemBank(transfer; guesses, slips), scalar_abilities),
            ("guess/slip MIRT $(typeof(distribution))",
                GuessAndSlipItemBank(mirt; guesses, slips), vector_abilities),
        ))
    end

    base = ItemBank2PL(difficulties, slopes)
    append!(fixtures, (
        ("2PL", base, [-1000.0, scalar_abilities..., 1000.0]),
        ("3PL", ItemBank3PL(difficulties, slopes, guesses), scalar_abilities),
        ("4PL", ItemBank4PL(difficulties, slopes, guesses, slips), scalar_abilities),
        ("fixed guess", GuessAndSlipItemBank(base; guesses = 0.2), scalar_abilities),
        ("fixed slip", GuessAndSlipItemBank(base; slips = 0.1), scalar_abilities),
        ("guess", GuessAndSlipItemBank(base; guesses), scalar_abilities),
        ("slip", GuessAndSlipItemBank(base; slips), scalar_abilities),
        ("certain true", GuessAndSlipItemBank(base; guesses = 1.0), scalar_abilities),
        ("certain false", GuessAndSlipItemBank(base; slips = 1.0), scalar_abilities),
        ("MIRT 2PL", ItemBank2PL(difficulties, mirt_slopes), vector_abilities),
        ("MIRT 3PL", ItemBank3PL(difficulties, mirt_slopes, guesses), vector_abilities),
        ("MIRT 4PL", ItemBank4PL(difficulties, mirt_slopes, guesses, slips), vector_abilities),
    ))

    cuts = [[-0.4, 0.6], [-0.8, 0.1, 0.9]]
    ranks = [[-1.0, 0.5], [0.0, 2.0, -0.7]]
    nominal = NominalItemBank(; ranks, discriminations = mirt_slopes, cut_points = cuts)
    gpcm = GPCMItemBank(; thresholds = cuts, discriminations = mirt_slopes)
    append!(fixtures, (
        ("nominal", nominal, vector_abilities),
        ("GPCM", gpcm, vector_abilities),
        ("scalar nominal", NominalItemBank(; ranks, discriminations = slopes, cut_points = cuts), scalar_abilities),
        ("scalar GPCM", GPCMItemBank(; thresholds = cuts, discriminations = slopes), scalar_abilities),
        ("one-row MIRT", ItemBank2PL(difficulties, reshape(slopes, 1, :)),
            [[x] for x in scalar_abilities]),
        ("polynomial", CdfItemBank(Logistic(), MonotonicPolynomial(difficulties, [[0.7], [1.3]])), scalar_abilities),
        ("B-spline", CdfItemBank(Logistic(), BSplinePredictor([BSplineBasis(4, [-2.0, 2.0]) for _ in 1:2],
            VectorOfVectors([[-2.0, -0.5, 0.5, 2.0], [-1.0, 0.0, 1.0, 3.0]]))),
            scalar_abilities),
        ("nested log wrapper", LogItemBank(base), scalar_abilities),
    ))

    shared = DichotomousPointsItemBank([-2.0, 0.0, 2.0], [0.1 0.2; 0.4 0.6; 0.9 0.8])
    multi = MultiGridDichotomousPointsItemBank(
        VectorOfVectors([[-2.0, 0.0, 2.0], [-3.0, -1.0, 1.0, 3.0]]),
        VectorOfVectors([[0.1, 0.4, 0.9], [0.2, 0.3, 0.7, 0.8]]))
    for (name, points) in (("shared grid", shared), ("per-item grid", multi),
            ("cached logs", DichotomousPointsWithLogsItemBank(shared)))
        for (smoother_name, smoother, abilities) in (
                ("nearest neighbor", NearestNeighborSmoother(), scalar_abilities),
                ("Gaussian", KernelSmoother(gauss_kern, [2.0, 2.0]), scalar_abilities),
                ("uniform", KernelSmoother(uni_kern, [2.0, 2.0]), scalar_abilities))
            push!(fixtures, ("$name $smoother_name",
                DichotomousSmoothedItemBank(points, smoother), abilities))
        end
    end

    for (name, inner, abilities) in fixtures
        @testset "$name" begin
            bank = LogItemBank(inner)
            @test bank.inner_bank === inner
            @test length(bank) == length(inner)
            @test eachindex(bank) == eachindex(inner)
            @test domdims(bank) == domdims(inner)
            @test DomainType(bank) == DomainType(inner)
            @test ResponseType(bank) == ResponseType(inner)
            for i in eachindex(bank)
                ir, inner_ir = ItemResponse(bank, i), ItemResponse(inner, i)
                @test item_params(bank, i) == item_params(inner, i)
                @test responses(ir) == responses(inner_ir)
                @test num_response_categories(ir) == num_response_categories(inner_ir)
                for θ in abilities
                    ps = resp_vec(ir, θ)
                    @test eltype(ps) <: ULogarithmic
                    @test log.(ps) == log_resp_vec(inner_ir, θ)
                    @test log_resp_vec(ir, θ) == log_resp_vec(inner_ir, θ)
                    for (j, outcome) in enumerate(responses(ir))
                        p = resp(ir, outcome, θ)
                        @test p isa ULogarithmic
                        # Shared paired evaluation may round differently from the scalar formula.
                        @test log(p) ≈ log(ps[j]) rtol=16eps(Float64)
                        @test log(p) == log_resp(inner_ir, outcome, θ)
                        @test log_resp(ir, outcome, θ) == log_resp(inner_ir, outcome, θ)
                    end
                    if ResponseType(bank) isa BooleanResponse
                        @test resp(ir, θ) == resp(ir, true, θ)
                        @test log_resp(ir, θ) == log_resp(inner_ir, θ)
                    end
                end
            end
        end
    end
end

@testset "logarithmic wrapper transformations" begin
    difficulties = [-0.5, 0.0, 0.75]
    guesses = [0.1, 0.2, 0.3]
    base = ItemBank2PL(difficulties, [1.0, 0.5, 1.5])
    bank = LogItemBank(GuessAndSlipItemBank(base; guesses))
    idxs = [3, 1]
    copied = @inferred subset(bank, idxs)
    viewed = @inferred subset_view(bank, idxs)
    for selected in (copied, viewed)
        @test selected isa LogItemBank{<:GuessAndSlipItemBank}
        @test length(selected) == length(idxs)
        for (i, j) in pairs(idxs)
            @test item_params(selected, i) == item_params(bank, j)
            @test resp_vec(ItemResponse(selected, i), 0.25) == resp_vec(ItemResponse(bank, j), 0.25)
        end
    end
    difficulties[3] = 1.25
    guesses[3] = 0.05
    @test item_params(viewed, 1) == item_params(bank, 3)
    @test item_params(copied, 1) == (; difficulty = 0.75, discrimination = 1.5, guess = 0.3)

    single = @inferred convert_parameter_type(Float32, bank)
    @test single isa LogItemBank{<:GuessAndSlipItemBank}
    params = @inferred item_params(single, 3)
    @test keys(params) == (:difficulty, :discrimination, :guess)
    @test all(x -> x isa Float32, params)
    @test eltype(resp_vec(ItemResponse(single, 3), 0.25f0)) === ULogarithmic{Float32}
    @test log_resp_vec(ItemResponse(single, 3), 0.25f0) ≈ log_resp_vec(ItemResponse(bank, 3), 0.25)
end

@testset "logarithmic categorical banks" begin
    cuts = [[-0.4, 0.6], [-0.8, 0.1, 0.9]]
    a = [0.7, 1.3]
    for inner in (NominalItemBank(; ranks = [[1, 2], [2, -1, 0]], cut_points = cuts, discriminations = a),
            GRMItemBank(; thresholds = cuts, discriminations = a),
            GPCMItemBank(; thresholds = cuts, discriminations = a))
        bank = LogItemBank(inner)
        copied = @inferred subset(bank, [2, 1])
        viewed = @inferred subset_view(bank, [2, 1])
        single = @inferred convert_parameter_type(Float32, bank)
        for (i, j) in enumerate((2, 1))
            ir = ItemResponse(inner, j)
            for selected in (copied, viewed)
                @test selected isa LogItemBank
                @test item_params(selected, i) == item_params(inner, j)
                @test responses(ItemResponse(selected, i)) == responses(ir)
                @test log_resp_vec(ItemResponse(selected, i), 0.25) == log_resp_vec(ir, 0.25)
            end
            ps = resp_vec(ItemResponse(single, j), 0.25f0)
            @test eltype(ps) === ULogarithmic{Float32}
            @test log.(ps) ≈ log_resp_vec(ir, 0.25)
        end
    end
end

@testset "prepared log evaluator forwarding" begin
    inner = ItemBank4PL([-0.5, 0.75], [1.0, 1.5], 0.2, 0.1)
    bank = LogItemBank(inner)
    for i in eachindex(bank)
        ir = ItemResponse(bank, i)
        evaluate = @inferred log_resp_vec(ir)
        @test evaluate === log_resp_vec(ItemResponse(inner, i))
        for θ in (-1000.0, 0.25, 1000.0)
            @test (@inferred evaluate(θ)) ≈ log_resp_vec(ir, θ)
        end
    end
end

@testset "underflow preservation" begin
    inner = ItemBank2PL([0.0], [1.0])
    ir = ItemResponse(LogItemBank(inner), 1)
    for (outcome, θ) in ((true, -1000.0), (false, 1000.0))
        @test resp(ItemResponse(inner, 1), outcome, θ) == 0.0
        p = resp(ir, outcome, θ)
        @test p > 0
        @test log(p) ≈ -1000.0
        @test log(p * p) ≈ -2000.0
    end
end

@testset "unsigned log probability comparisons" begin
    ext = Base.get_extension(FittedItemBanks, :TestExt)
    for a in (-1.2482736303037976, -1000.)
        p, q = exp(ULogarithmic, a), exp(ULogarithmic, nextfloat(a))
        @test ext.probability_isapprox(p,q;rtol=1e-10,atol=0)
        @test ext.probability_isapprox(q,p;rtol=1e-10,atol=0)
        @test !ext.probability_isapprox(p,exp(ULogarithmic,a+1);rtol=1e-10,atol=0)
    end
end
