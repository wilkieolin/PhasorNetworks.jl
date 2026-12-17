# Keyword annotations and Zygote specializations (X13).
#
# A keyword annotated with a UnionAll written inline, e.g. `scale::AbstractVector{<:Real}`,
# has its type check lowered to code that builds the type on every call, with a
# fresh type variable each time. Zygote differentiates that code, so every
# gradient call compiles a new `_pullback` specialization (its argument types
# contain the fresh type variable). Nothing is ever reused: the method table
# grows by one entry per call and dispatch slows with it. In a training loop the
# attention forward pass went from 23 ms to 115 ms over 2,000 gradient calls.
#
# The test counts `Zygote._pullback` specializations across repeated gradient
# calls. After warm-up the count must not change.

import Zygote

_n_pullback_specializations() =
    sum(length(collect(Base.specializations(m))) for m in methods(Zygote._pullback))

function _specialization_growth(f, x; warmup::Int = 5, calls::Int = 40)
    for _ in 1:warmup
        Zygote.gradient(f, x)
    end
    n0 = _n_pullback_specializations()
    for _ in 1:calls
        Zygote.gradient(f, x)
    end
    return _n_pullback_specializations() - n0
end

function kwarg_specialization_tests()
    @testset "keyword annotations do not leak Zygote specializations (X13)" begin
        rng = Xoshiro(13)

        @testset "score_scale" begin
            scores = 2f0 .* rand(rng, Float32, 2, 4, 3) .- 1f0
            ps = (scale = [3f0],)
            f(p) = sum(PhasorNetworks.score_scale(scores; scale = p.scale))
            @test _specialization_growth(f, ps) == 0
            # value and gradient are what the formula says
            @test PhasorNetworks.score_scale(scores; scale = ps.scale) ≈ exp.(3f0 .* scores) ./ 4
            g = Zygote.gradient(f, ps)[1].scale
            @test g ≈ [sum(scores .* exp.(3f0 .* scores)) / 4]
            # the keyword still has to be a vector
            @test_throws TypeError PhasorNetworks.score_scale(scores; scale = 3f0)
        end

        @testset "attend (2D similarity path)" begin
            D, L, B = 8, 3, 2
            q = Phase.(2f0 .* rand(rng, Float32, D, 1, B) .- 1f0)
            k = Phase.(2f0 .* rand(rng, Float32, D, L, B) .- 1f0)
            ps = (scale = [2f0],)
            f(p) = sum(Float32.(attend(q, k, k; scale = p.scale)[1]))
            @test _specialization_growth(f, ps) == 0
        end
    end
end
