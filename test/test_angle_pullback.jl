using Test
using PhasorNetworks
using PhasorNetworks: CTA_EPS
using Zygote
using ChainRulesCore

# X16 (arc_experiments, 2026-12-28): complex_to_angle's pullback against central
# finite differences of the primal formula, including small states that the
# pre-X16 hard gate (|z| < 1e-3 → zero cotangent) dropped. On trained keyword
# SSMs ~0.9 % of the input layer's states sit in 1e-5 ≤ |z| < 1e-3 and carry real
# gradient. Fails on the gate, passes with the smooth floor ȳ·i·z/(π(|z|²+ε²)).

# Cotangent of L = Σ c .* complex_to_angle(z) w.r.t. z, by finite differences on
# the Float64 formula angle(z)/π: ∂L/∂Re z + i ∂L/∂Im z.
function _cta_fd(z::ComplexF64, c::Float64)
    f(w) = c * angle(w) / π
    h = 1e-4 * abs(z)
    dre = (f(z + h) - f(z - h)) / (2h)
    dim = (f(z + im * h) - f(z - im * h)) / (2h)
    return complex(dre, dim)
end

function _cta_pullback(z::AbstractArray, c::AbstractArray; kw...)
    g = Zygote.gradient(w -> sum(c .* complex_to_angle(w; kw...)), z)[1]
    return g
end

function angle_pullback_tests()
    @testset "complex_to_angle pullback (X16)" begin
        mags = Float32[1f-5, 3f-5, 1f-4, 3f-4, 9f-4, 1f-2, 1f0, 7f0]
        thetas = Float32[0.3f0, 1.9f0, -2.4f0, 3.0f0]
        z = ComplexF32[m * cis(t) for m in mags for t in thetas]
        c = Float32[1 + 0.25f0 * mod(i, 5) for i in 1:length(z)] .* ifelse.(isodd.(1:length(z)), 1f0, -1f0)

        @testset "matches finite differences, small states included" begin
            g = _cta_pullback(z, c)
            @test g isa AbstractArray{<:Complex}
            # relative error = the smooth floor's ε²/|z|² plus Float32 rounding
            for i in eachindex(z)
                fd = _cta_fd(ComplexF64(z[i]), Float64(c[i]))
                rel = abs(ComplexF64(g[i]) - fd) / abs(fd)
                @test rel <= (Float64(CTA_EPS) / Float64(abs(z[i])))^2 + 2e-6
            end
            # the states the old gate zeroed carry their full gradient
            small = findall(w -> 1f-5 <= abs(w) < 1f-3, z)
            @test !isempty(small)
            @test all(abs.(g[small]) .> 0)
            exact = filter(i -> abs(z[i]) >= 100 * CTA_EPS, small)
            @test all(abs.(g[exact]) .≈ abs.(c[exact]) ./ (Float32(π) .* abs.(z[exact])))
        end

        @testset "finite and bounded at and near z = 0" begin
            z0 = ComplexF32[0, 1f-30 * cis(0.7f0), 1f-9 * cis(-1.1f0), CTA_EPS * cis(2.0f0)]
            g0 = _cta_pullback(z0, ones(Float32, 4))
            @test all(isfinite, g0)
            @test g0[1] == 0
            bound = 1 / (2 * Float32(π) * CTA_EPS)
            @test all(abs.(g0) .<= bound * (1 + 1f-5))
            @test abs(g0[4]) ≈ bound rtol = 1f-4          # the maximum, at |z| = ε
        end

        @testset "eps keyword" begin
            g = _cta_pullback(z, c; eps = 1f-2)
            i = findfirst(w -> abs(w) ≈ 1f-2, z)
            # relative damping ε²/(|z|²+ε²) = 1/2 at |z| = ε
            @test abs(g[i]) ≈ abs(c[i]) / (2 * Float32(π) * abs(z[i])) rtol = 1f-4
        end

        @testset "threshold keyword (deprecated) reproduces the gate" begin
            g = @test_logs (:warn, r"deprecated") match_mode = :any _cta_pullback(z, c; threshold = 1f-3)
            @test all(iszero, g[abs.(z) .< 1f-3])
            big = abs.(z) .>= 1f-3
            @test g[big] ≈ _cta_pullback(z, c)[big] rtol = 1f-5
        end

        @testset "forward unchanged by keywords" begin
            @test complex_to_angle(z) == complex_to_angle(z; eps = 1f-2) == complex_to_angle(z; threshold = 1f-3)
        end

        if @isdefined(GPU_AVAILABLE) && GPU_AVAILABLE
            @testset "GPU pullback equals CPU" begin
                zg = GPU_DEV(z); cg = GPU_DEV(c)
                gg = Array(_cta_pullback(zg, cg))
                @test gg ≈ _cta_pullback(z, c) rtol = 1f-5
            end
        end
    end
end
