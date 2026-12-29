using Distributions: Logistic
using FittedItemBanks
using FittedItemBanks: convert_parameter_type, item_params, params_per_item

@testset "4PL asymptotes" begin
    guesses, slips = [0.2], [0.1]
    for (name, bank, abilities) in (
            ("unidimensional", ItemBank4PL([0.0], [1.5], guesses, slips),
                (-1000.0, 0.0, 1000.0)),
            ("MIRT", ItemBankMirt4PL([0.0], [1.5; 0.5;;], guesses, slips),
                ([-1000.0, -1000.0], [0.0, 0.0], [1000.0, 1000.0])))
        @testset "$name" begin
            ir = ItemResponse(bank, 1)
            for (θ, p) in zip(abilities, (0.2, 0.55, 0.9))
                @test resp(ir, θ) ≈ p
                @test resp_vec(ir, θ) ≈ [1 - p, p]
                @test log_resp_vec(ir, θ) ≈ [log1p(-p), log(p)]
            end
            @test params_per_item(bank) == 4
        end
    end

    mixed = ItemBank4PL([0.0], [1.5], Float32[0.25], [0.1])
    @test resp(ItemResponse(mixed, 1), 0.0) ≈ 0.575

    for (g, s) in ((0.2, 0.1), (0.2f0, 0.1f0), (big"0.2", big"0.1"), (0.2f0, 0.1))
        fixed = FittedItemBanks.FixedGuessSlipItemBank(g, s, ItemBank2PL([0.0], [1.5]))
        @test eltype(fixed.guesses) === eltype(fixed.slips) === promote_type(typeof(g), typeof(s))
        @test resp(ItemResponse(fixed, 1), 0.0) ≈ (g + (1 - s)) / 2
    end
end

@testset "Guess/slip parameter conversion" begin
    inner = CdfItemBank(Logistic(); difficulties = [-0.5, 0.25], discriminations = [1.0, 1.5])
    guesses = [0.2, 0.15]
    slips = [0.1, 0.05]
    banks = (
        ("guess and slip", GuessAndSlipItemBank(guesses, slips, inner)),
        ("guess only", GuessItemBank(guesses, inner)),
        ("slip only", SlipItemBank(slips, inner)),
        ("fixed guess", FixedGuessItemBank(0.2, inner)),
        ("fixed slip", FixedSlipItemBank(0.1, inner)),
    )

    for (name, bank) in banks, T in (Float32, Float64, BigFloat)
        @testset "$name to $T" begin
            converted = convert_parameter_type(T, bank)
            @test eltype(converted.guesses) === T
            @test eltype(converted.slips) === T
            @test converted.guesses == T.(bank.guesses)
            @test converted.slips == T.(bank.slips)
            @test eltype(converted.inner_bank.predictor.difficulties) === T
            @test eltype(converted.inner_bank.predictor.discriminations) === T
            @test converted.inner_bank.response_function.distribution isa Logistic{T}
            @test params_per_item(converted) == params_per_item(bank)

            atol = 8 * max(eps(Float64), eps(T))
            for idx in eachindex(bank)
                @test keys(item_params(converted, idx)) == keys(item_params(bank, idx))
                for ability in (-3.0, 0.0, 2.0), outcome in (false, true)
                    expected = resp(ItemResponse(bank, idx), outcome, ability)
                    actual = resp(ItemResponse(converted, idx), outcome, T(ability))
                    @test isapprox(actual, expected; atol, rtol = 0)
                end
            end
        end
    end
end

@testset "Typed guess/slip constructors" begin
    inner = CdfItemBank(Logistic(); difficulties = [0.0, 0.5], discriminations = [1.0, 1.5])
    for T in (Float32, BigFloat)
        guesses = T[0.2, 0.15]
        slips = T[0.1, 0.05]
        for (bank, expected_guesses, expected_slips) in (
            (GuessItemBank(guesses, inner), guesses, zeros(T, 2)),
            (SlipItemBank(slips, inner), zeros(T, 2), slips),
            (FixedGuessItemBank(guesses[1], inner), fill(guesses[1], 2), zeros(T, 2)),
            (FixedSlipItemBank(slips[1], inner), zeros(T, 2), fill(slips[1], 2)),
        )
            @test eltype(bank.guesses) === T
            @test eltype(bank.slips) === T
            @test bank.guesses == expected_guesses
            @test bank.slips == expected_slips
        end
    end
end
