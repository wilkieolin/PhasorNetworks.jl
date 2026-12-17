"""
MakeSpiking - a layer to include in Chains to convert phase tensors
into SpikeTrains
"""
struct MakeSpiking <: Lux.AbstractLuxLayer
    spk_args::SpikingArgs
    repeats::Int
    tspan::Tuple{<:Real, <:Real}
    offset::Real
end

function MakeSpiking(spk_args::SpikingArgs, repeats::Int)
    return MakeSpiking(spk_args, repeats, (0.0f0, spk_args.t_period * repeats), 0.0f0)
end

function (a::MakeSpiking)(x::AbstractArray, params::LuxParams, state::NamedTuple)
    train = phase_to_train(x, spk_args = a.spk_args, repeats = a.repeats, offset = a.offset)
    call = SpikingCall(train, a.spk_args, a.tspan)
    return call, state
end

function (a::MakeSpiking)(x::ODESolution, params::LuxParams, state::NamedTuple)
    train = solution_to_train(x, a.tspan, spk_args = a.spk_args, offset = 0.0f0)
    call = SpikingCall(train, a.spk_args, a.tspan)
    return call, state
end

# Extend Lux.Flatten for SpikeTrain and SpikingCall types, preserving the last dimension (batch)
function (f::Lux.FlattenLayer)(x::SpikeTrain, params::LuxParams, state::NamedTuple)
    original_shape = x.shape
    N_dims = length(original_shape)

    if N_dims == 0
        # Cannot meaningfully flatten a 0-dimensional SpikeTrain for batch processing
        return x, state
    end

    local new_shape::Tuple
    local feature_shape_tuple::Tuple

    if N_dims == 1 # Input is (Batch,), new shape will be (1, Batch)
        batch_size = original_shape[1]
        new_shape = (1, batch_size)
        feature_shape_tuple = () # No feature dimensions to flatten
    else # Input is (F1, ..., Fk, Batch), new shape (F1*...*Fk, Batch)
        batch_size = original_shape[end]
        feature_shape_tuple = original_shape[1:end-1]
        num_features_flat = prod(feature_shape_tuple)
        new_shape = (num_features_flat, batch_size)
    end

    # Convert original indices to new CartesianIndices for the new_shape
    new_indices = map(x.indices) do original_idx_val
        # Ensure original_idx_val is CartesianIndex for original_shape
        ci_orig::CartesianIndex = original_idx_val isa CartesianIndex ? 
                                  original_idx_val : 
                                  CartesianIndices(original_shape)[original_idx_val]
        
        # Batch index is the component corresponding to the last dimension of original_shape
        batch_val = ci_orig[N_dims]

        # Extract feature coordinates as a tuple of integers
        # For N_dims=1, (N_dims - 1) is 0, so ntuple returns ()
        feature_coords_as_tuple = ntuple(d -> ci_orig[d], N_dims - 1)
        
        # Calculate linear index for the (potentially) flattened features
        # If feature_shape_tuple is empty (e.g. original was (Batch,)), linear_feature_idx is 1.
        linear_feature_idx = isempty(feature_shape_tuple) ? 
                             1 : 
                             LinearIndices(feature_shape_tuple)[feature_coords_as_tuple...]
        
        CartesianIndex(linear_feature_idx, batch_val)
    end

    flattened_train = SpikeTrain(new_indices, x.times, new_shape, x.offset, x.charges)
    return flattened_train, state
end

function (f::Lux.FlattenLayer)(x::SpikeTrainGPU, params::LuxParams, state::NamedTuple)
    original_shape = x.shape
    N_dims = length(original_shape)

    if N_dims == 0
        return x, state
    end

    local new_shape::Tuple
    local feature_shape_tuple::Tuple

    if N_dims == 1 # Input is (Batch,), new shape will be (1, Batch)
        batch_size = original_shape[1]
        new_shape = (1, batch_size)
        feature_shape_tuple = ()
    else # Input is (F1, ..., Fk, Batch), new shape (F1*...*Fk, Batch)
        batch_size = original_shape[end]
        feature_shape_tuple = original_shape[1:end-1]
        num_features_flat = prod(feature_shape_tuple)
        new_shape = (num_features_flat, batch_size)
    end

    # Convert original linear_indices (for N-D shape) to new CartesianIndices (for 2D shape) on CPU
    linear_indices_cpu = Array(x.linear_indices)
    cart_indices_obj_orig = CartesianIndices(original_shape)
    original_cart_indices_cpu = map(li -> cart_indices_obj_orig[li], linear_indices_cpu)

    new_cart_indices_cpu = map(original_cart_indices_cpu) do ci_orig
        batch_val = ci_orig[N_dims]
        feature_coords_as_tuple = ntuple(d -> ci_orig[d], N_dims - 1)
        linear_feature_idx = isempty(feature_shape_tuple) ? 1 : LinearIndices(feature_shape_tuple)[feature_coords_as_tuple...]
        CartesianIndex(linear_feature_idx, batch_val)
    end
    
    # SpikeTrainGPU constructor takes AbstractArray for indices (here, CPU Array of CartesianIndex),
    # moves it to the device `x.times` lives on, and computes new linear_indices for new_shape.
    flattened_train = SpikeTrainGPU(new_cart_indices_cpu, x.times, new_shape, x.offset, x.charges)
    return flattened_train, state
end

function (f::Lux.FlattenLayer)(call::SpikingCall, params::LuxParams, state::NamedTuple)
    flattened_train, _ = f(call.train, params, state) # Dispatch to SpikeTrain or SpikeTrainGPU method
    new_call = SpikingCall(flattened_train, call.spk_args, call.t_span)
    return new_call, state
end

"""
Extension of dropout to SpikeTrains
"""
function dropout(rng::AbstractRNG, x::SpikingCall, p::T, training, invp::T, dims) where {T}
    train = x.train
    n_s = length(train.indices)

    keep_inds = to_device_of(train.times, rand(rng, Float32, (n_s)) .>= p)
    new_inds = train.indices[keep_inds]
    new_tms = train.times[keep_inds]
    new_q = _sel_charges(train.charges, keep_inds)
    new_train = on_gpu(train) ?
        SpikeTrainGPU(new_inds, new_tms, train.shape, train.offset, new_q) :
        SpikeTrain(new_inds, new_tms, train.shape, train.offset, new_q)
    new_call = SpikingCall(new_train, x.spk_args, x.t_span)

    return new_call, (), rng
end


"""
    ComplexBias <: LuxCore.AbstractLuxLayer

Layer that adds learnable complex-valued biases to phase networks.

# Fields
- `dims`: Dimensions of the bias terms
- `init_bias`: Function to initialize bias values (default: ones)

# Initialization Options
- `default_bias`: `1 + 0.01i` (unit magnitude, ≈0.01 rad off the real axis)
- `real_bias`: exactly `1 + 0i` (the pre-2026-10 default)
- `zero_bias`: Initialize with zeros
- Custom initialization function with signature (rng, dims) -> ComplexF32 array

Used as a component in [`PhasorDense`](@ref) and [`PhasorConv`](@ref) layers
to provide phase shifts in the complex plane.
"""
struct ComplexBias <: LuxCore.AbstractLuxLayer
    dims
    init_bias
end

"""
    DEFAULT_BIAS_IMAG = 0.01f0

Imaginary part of [`default_bias`](@ref). Real weights and a real bias keep the
real axis invariant: if every input phase is 0 or ±1 (e.g. a blank image row),
every potential is exactly real and units park exactly on the Dirac slot edge
θ = ±1 (see [`_spike_dt`](@ref)), where the side chosen depends on the sign of a
floating-point zero. A small imaginary part breaks that invariance. It is a
constant, so initialisation consumes no random numbers and weight inits are
unchanged.
"""
const DEFAULT_BIAS_IMAG = 0.01f0

"""
    default_bias(rng, dims) -> ComplexF32 array

Default bias initialiser: `1 + DEFAULT_BIAS_IMAG·i` everywhere (≈0.01 rad off
the real axis; see [`DEFAULT_BIAS_IMAG`](@ref)). Use [`real_bias`](@ref) for the
previous exactly-real `1 + 0i`.
"""
function default_bias(rng::AbstractRNG, dims::Tuple{Vararg{Int}})
    return fill(ComplexF32(1f0, DEFAULT_BIAS_IMAG), dims)
end

"""
    real_bias(rng, dims) -> ComplexF32 array

Exactly-real unit bias `1 + 0i` — the default before 2026-10. Keeps the real axis
invariant under real weights; see [`DEFAULT_BIAS_IMAG`](@ref).
"""
function real_bias(rng::AbstractRNG, dims::Tuple{Vararg{Int}})
    return ones(ComplexF32, dims)
end

function zero_bias(rng::AbstractRNG, dims::Tuple{Vararg{Int}})
    return zeros(ComplexF32, dims)
end

function ComplexBias(dims::Tuple{Vararg{Int}}; init_bias = default_bias)
    if init_bias === nothing
        init_bias = (rng, dims) -> zeros(ComplexF32, dims)
    end

    return ComplexBias(dims, init_bias)
end

function Base.show(io::IO, b::ComplexBias)
    print(io, "ComplexBias($(b.dims))")
end

function (b::ComplexBias)(x::AbstractArray{<:Complex}, params::LuxParams, state::NamedTuple)
    bias_val = params.bias_real .+ 1.0f0im .* params.bias_imag
    return x .+ bias_val, state 
end

function (b::ComplexBias)(params::LuxParams, state::NamedTuple; offset::Real = 0.0f0, spk_args::SpikingArgs)
    bias_val = params.bias_real .+ 1.0f0im .* params.bias_imag
    return t -> bias_current(bias_val, t, offset, spk_args)
end

function Lux.initialparameters(rng::AbstractRNG, bias::ComplexBias)
    bias = bias.init_bias(rng, bias.dims)
    bias_real = real.(bias)
    bias_imag = imag.(bias)
    params = (bias_real = bias_real, bias_imag = bias_imag)
    return params
end

function Lux.initialstates(rng::AbstractRNG, bias::ComplexBias)
    # ComplexBias is stateless by itself, but Lux convention is to return an empty NamedTuple
    # if no specific state is needed.
    return NamedTuple()
end

"""
    PhasorDense <: Lux.AbstractLuxLayer

A dense (fully-connected) layer for phase-valued and spiking neural networks
with per-channel oscillator dynamics. Operates on inputs that have already
been moved into the phase domain — for continuous complex-valued sequences
use [`PhasorResonant`](@ref) (or [`ResonantSTFT`](@ref) when ω should be
trainable) as the encoder upstream.

Dispatches on input type AND dimensionality:
- 2D Phase `(C, B)` → angle_to_complex → 2D complex → activation → complex_to_angle
- 3D Phase `(C, L, B)` → Dirac discretization with causal convolution
  → derotation to static phase frame (`−conj(·)` at integer T with shared
  ω = 2π, matching `unrotate_solution`) → activation → complex_to_angle.
  The output frame matches the 2D Phase MLP and the ODE-via-`unrotate_solution`
  pair, so 3D Phase Dirac, 2D Phase static, and SpikingCall ODE all return
  comparable phases. (Pre-2026-05-15 this dispatch returned rotating-frame
  phases — see `docs/three_view_mismatch_analysis.md` §4.1 for context.)
- SpikingCall → convert to CurrentCall, delegate
- CurrentCall → single-stage ODE `dz/dt = k·z + W·I(t)`

A 2D Complex helper dispatch is kept as an internal building block for the
2D Phase path (it does the matmul + bias step on already-complex data); it
is not part of the documented forward-pass surface.

# Fields
- `in_dims::Int`: Input feature dimension
- `out_dims::Int`: Output feature dimension
- `activation::Function`: Normalization function (Complex → Complex)
- `use_bias::Bool`: Whether to apply complex bias
- `init_weight::Function`: Weight initializer `(rng, out, in) -> Matrix`
- `init_bias::Function`: Bias initializer `(rng, dims) -> ComplexF32 array`
- `init_mode::Symbol`: Initialization mode for dynamics (`:default` or `:hippo`)
- `return_type::SolutionType`: Output format for spiking inputs
  (`:phase`, `:potential`, `:current`, `:spiking`). For `:phase` over a
  `SpikingCall`/`CurrentCall` input, the layer returns the **dense
  per-save-point** Phase trajectory of the ODE solver
  (`Vector{Matrix{Phase}}` of length `≈ L·T/dt + 1`), not a
  `(C_out, L, B)` tensor — the dense form preserves sub-period
  transients. To obtain `(C_out, L, B)` per-period phases (e.g. to
  compare against the discrete Dirac path or feed a downstream
  consumer that expects a Phase tensor), pull the raw `ODESolution`
  via `:potential` and call [`sample_phases_at_periods`](@ref).
- `init_log_neg_lambda::Union{Float32, Nothing}`: Optional uniform override
  for the initial value of `log_neg_lambda`. When `nothing` (default), each
  `init_mode` uses its own preset (see *Init Modes* below). Useful at long
  sequence lengths `L` where the per-mode default produces
  `λ·L < log(eps(Float32))` and the kernel underflows.

# Parameters (always present)
- `weight` — `(out, in)` Float32
- `log_neg_lambda` — `(out,)` Float32, per-channel decay (always trainable)
- `bias_real`, `bias_imag` — `(out,)` Float32 (when `use_bias=true`)

# State
Empty — `ω` and `T` are derived on demand from `spk_args.t_period` via
[`period_to_angfreq`](@ref). No per-layer `omega` is stored.

# Shared-ω ideal
Every channel in this layer carries the same carrier frequency
`ω = period_to_angfreq(spk_args.t_period)` (`2π` by default). This is the
theoretical ideal the derivations assume: phase comparisons with downstream
phase-locked layers are exact only when the carrier is shared. Cross-channel
diversity comes from `λ` and the weight matrix, not from `ω`. Real devices
have frequency spread; that is modelled as a non-ideality on top of this
layer, not by changing it (see `docs/devices.md`). Use
[`ResonantSTFT`](@ref) when channel-dependent ω is the design goal
(frequency decomposition); it re-encodes its outputs at one shared `ω` so the
rest of the network can resume phase-locked operation.

# Init Modes
- `:default` — `log_neg_lambda = fill(log(0.2), out)`, single timescale
  (τ = 5 steps for every channel).
- `:hippo`   — `log_neg_lambda` from the log-spaced HiPPO-LegS λ spectrum
  ([`hippo_legs_diagonal`](@ref)): per-channel time-constants span
  τ ∈ [`HIPPO_TAU_MIN`, `HIPPO_TAU_MAX`] (short recent detail through a
  long memory tape). ω stays at `2π`. Note λ only shapes dynamics in the
  3D SSM / ODE path — it is a no-op in the 2D static path.

When `init_log_neg_lambda` is set, it replaces the per-channel value
uniformly across `out` for both modes (overrides the HiPPO spread in
`:hippo`).

# Hill emission (opt-in)
- `emit_n::Real = Inf` — emission sharpness. `Inf` (default) = today's rule:
  every output is emitted with unit amplitude (bit-identical to the layer
  without this option). Finite `n` (`n = 1` primary): the output state `z`
  is emitted as charge `q = rⁿ/(rⁿ+θⁿ)`, `r = |z|`, with the phase of `z`
  ([`hill_charge`](@ref)). 3D Phase / [`Charged`](@ref) dispatch: returns a
  `Charged` stream. `:spiking` return: each spike of the train carries its
  charge (`train.charges`), computed from the cycle-sample `|u|` mapped to
  Dirac units, `r = |u| / g` with `g = 2·t_window·spk_scale` (the integral of
  one spike's current kernel), so θ means the same in both paths.
- `init_log_theta::Real = 0` — initial `log θ` (Dirac units). Stored in the
  parameters as `log_theta` (1-element) so each copy in a `ScanStack` holds
  its own θ.
- `learn_theta::Bool = false` — when `false`, θ receives no gradient
  (`ignore_derivatives`). Note: an optimiser with decoupled weight decay
  still shrinks a frozen leaf; exclude `log_theta` from decay or reset it.

The layer also accepts a [`Charged`](@ref) input (3D discrete) and a spike
train with `charges`: every input spike then enters with amplitude `q`.

See also: [`PhasorConv`](@ref), [`PhasorFixed`](@ref), [`ComplexBias`](@ref)
"""
struct PhasorDense <: Lux.AbstractLuxLayer
    in_dims::Int
    out_dims::Int
    activation::Function
    use_bias::Bool
    init_weight::Function
    init_bias::Function
    init_mode::Symbol
    return_type::SolutionType
    init_log_neg_lambda::Union{Vector{Float32}, Nothing}  # nothing → use init_mode default; otherwise per-channel override
    hippo_tau_max::Union{Float32, Nothing}   # :hippo λ-range knob; nothing → HIPPO_TAU_MAX
    hippo_tau_min::Union{Float32, Nothing}   # :hippo λ-range knob; nothing → HIPPO_TAU_MIN
    spk_args::SpikingArgs
    emit_n::Float32          # Hill emission sharpness; Inf = off (unit-amplitude emission)
    init_log_theta::Float32  # initial log θ (Dirac units), params.log_theta when emitting
    learn_theta::Bool        # θ trainable?
end

function PhasorDense(shape::Pair{<:Integer,<:Integer},
                    activation = normalize_to_unit_circle;
                    return_type::SolutionType = SolutionType(:spiking),
                    init_bias = default_bias,
                    use_bias::Bool = true,
                    init_weight = nothing,
                    init = nothing,
                    init_mode::Symbol = :default,
                    init_log_neg_lambda::Union{Real, AbstractVector{<:Real}, Nothing} = nothing,
                    hippo_tau_max::Union{Real, Nothing} = nothing,
                    hippo_tau_min::Union{Real, Nothing} = nothing,
                    spk_args::SpikingArgs = SpikingArgs(),
                    emit_n::Real = Inf,
                    init_log_theta::Real = 0f0,
                    learn_theta::Bool = false,
                    kwargs...)
    # Handle backward compatibility: 'init' kwarg maps to init_weight
    if init_weight === nothing && init !== nothing
        init_weight = init
    elseif init_weight === nothing
        init_weight = glorot_uniform
    end
    init_mode in (:default, :hippo) ||
        throw(ArgumentError("init_mode must be :default or :hippo (got :$init_mode). " *
                            "The :uniform mode was removed because it spread ω across " *
                            "channels; the ideal layers share one ω, and device frequency " *
                            "spread is modelled separately (docs/devices.md). For multi-" *
                            "timescale dynamics use :hippo."))
    out = shape[2]
    lnl_vec = if init_log_neg_lambda === nothing
        nothing
    elseif init_log_neg_lambda isa Real
        fill(Float32(init_log_neg_lambda), out)
    else
        @assert length(init_log_neg_lambda) == out "init_log_neg_lambda must have length $(out), got $(length(init_log_neg_lambda))"
        Float32.(collect(init_log_neg_lambda))
    end
    return PhasorDense(shape[1], shape[2],
                        activation,
                        use_bias,
                        init_weight,
                        init_bias,
                        init_mode,
                        return_type,
                        lnl_vec,
                        hippo_tau_max === nothing ? nothing : Float32(hippo_tau_max),
                        hippo_tau_min === nothing ? nothing : Float32(hippo_tau_min),
                        spk_args,
                        _check_emit_n(emit_n),
                        Float32(init_log_theta),
                        learn_theta)
end

_emits(l) = isfinite(l.emit_n)

# Per-mode log_neg_lambda initializer. ω is no longer materialized here —
# it's derived from `spk_args.t_period` at call sites (see `_get_omega`).
# When `init_log_neg_lambda` is supplied (as a vector from the constructor
# — even for a scalar override the constructor lifts it to a per-channel
# vector), it overrides whichever mode-default would apply.
function _init_dynamics(l::PhasorDense)
    if l.init_log_neg_lambda !== nothing
        return copy(l.init_log_neg_lambda)
    elseif l.init_mode == :hippo
        λ_init, _ = hippo_legs_diagonal(l.out_dims;
                                        tau_max = l.hippo_tau_max, tau_min = l.hippo_tau_min)
        return log.(-λ_init)
    else  # :default
        return fill(Float32(log(0.2)), l.out_dims)
    end
end

# Helper to get the shared carrier ω from the layer's spk_args. Single
# source of truth: `period_to_angfreq(spk_args.t_period) = 2π/t_period`.
# Kept as a function so that adding a back-channel for the rare
# scalar-trainable-ω experiment later wouldn't require touching every
# call site.
_get_omega(l::PhasorDense) = period_to_angfreq(l.spk_args.t_period)

function Lux.initialparameters(rng::AbstractRNG, l::PhasorDense)
    W = l.init_weight(rng, l.out_dims, l.in_dims)
    log_neg_lambda = _init_dynamics(l)

    parameters = (weight = W, log_neg_lambda = log_neg_lambda)

    if l.use_bias
        bias = l.init_bias(rng, (l.out_dims,))
        parameters = merge(parameters, (bias_real = Float32.(real.(bias)),
                                         bias_imag = Float32.(imag.(bias))))
    end
    if _emits(l)
        parameters = merge(parameters, (log_theta = Float32[l.init_log_theta],))
    end

    return parameters
end

Lux.initialstates(::AbstractRNG, ::PhasorDense) = NamedTuple()

# ---- 2D Complex dispatch: W * x + bias, no activation ----

function (a::PhasorDense)(x::AbstractArray{<:Complex}, params::LuxParams, state::NamedTuple)
    y_real = params.weight * real.(x)
    y_imag = params.weight * imag.(x)
    y = y_real .+ 1.0f0im .* y_imag

    if a.use_bias
        bias_val = params.bias_real .+ 1.0f0im .* params.bias_imag
        y = y .+ bias_val
    end

    return y, state
end

# ---- 2D Phase dispatch ----

function (a::PhasorDense)(x::AbstractArray{<:Phase}, params::LuxParams, state::NamedTuple)
    _emits(a) && throw(ArgumentError("PhasorDense: Hill emission (emit_n < Inf) is implemented for the 3D (C, L, B) Dirac path and the spiking path only"))
    xz = angle_to_complex(x)
    y, st_new = a(xz, params, state)
    y_normalized = a.activation(y)
    y_phase = complex_to_angle(y_normalized)
    return y_phase, st_new
end

# ---- 3D Phase dispatch ----

function (a::PhasorDense)(x::AbstractArray{<:Phase, 3}, params::LuxParams, state::NamedTuple)
    return _forward_3d_dirac(a, x, params, state)
end

# Charged input (Hill emission upstream): each input spike has amplitude q.
function (a::PhasorDense)(x::Charged, params::LuxParams, state::NamedTuple)
    return _forward_3d_dirac(a, x, params, state)
end

# ---- 3D Phase Dirac path ----

function _forward_3d_dirac(a::PhasorDense, x::Union{AbstractArray{<:Phase, 3}, Charged},
                           params::LuxParams, state::NamedTuple)
    return _dense_dirac_out(a, _dense_dirac_Z(a, x, params), params), state
end

# Complex state field Z (C_out, L, B) of the Dirac path, in the static frame —
# the quantity whose amplitude r = |Z| Hill emission turns into charge.
function _dense_dirac_Z(a::PhasorDense, x::Union{AbstractArray{<:Phase, 3}, Charged},
                        params::LuxParams)
    λ = -exp.(params.log_neg_lambda)
    # ω·T = 2π by construction since both come from a.spk_args.t_period
    # via period_to_angfreq — this invariant is what makes the `−conj(.)`
    # frame correction below collapse to a single complex conjugate.
    ω_scalar = _get_omega(a)
    ω = zero(λ) .+ ω_scalar
    T = a.spk_args.t_period
    L = size(x, 2)

    Z = causal_conv_dirac(x, params.weight, λ, ω, T)

    if a.use_bias
        # Per-period bias drive accumulated through the SSM kernel —
        # the discrete equivalent of `bias_current` in the CurrentCall
        # path. The bias is encoded with the **same** spike-time
        # semantics as the data input: a complex bias `b` is
        # interpreted as a phantom spike at time
        # `t_s = phase_to_time(arg(b)) = T·(arg(b)/π/2 + 0.5)` with
        # magnitude `|b|`, which the receiving oscillator integrates
        # over the remaining `dt(b) = T·(0.5 − arg(b)/π/2)`. Without
        # the `exp(k·dt(b))` factor the bias would land in a different
        # sub-frame than the signal (signal carries `exp(k·dt(θ_in))`
        # via `causal_conv_dirac`, bias carried only the raw `b`),
        # which then mismatches `bias_current` after `unrotate_solution`
        # in the ODE path. See `docs/three_view_mismatch_analysis.md`.
        bias_val = params.bias_real .+ 1.0f0im .* params.bias_imag       # (C,)
        bphase = angle.(bias_val) ./ Float32(π)                           # (C,) ∈ [-1,1]
        dt_b = _spike_dt(bphase, T)                              # (C,)
        k_c  = ComplexF32.(λ .+ 1im .* ω)                                 # (C,)
        b_eff = abs.(bias_val) .* exp.(k_c .* dt_b)                       # (C,)
        G = bias_kernel_accumulation(λ, ω, T, L)                          # (C, L)
        Z = Z .+ reshape(b_eff, :, 1, 1) .* reshape(G, size(G, 1), size(G, 2), 1)
    end

    # Frame correction (docs/three_view_mismatch_analysis.md §4.1):
    # `causal_conv_dirac` accumulates the spike-time → period-end carrier
    # rotation `exp(iω·dt)` into Z (and the bias accumulator above carries
    # the matching rotation for `b`). To recover the **static phase frame**
    # at integer sample times t = n·T (the same convention the 2D Phase
    # MLP and the ODE-via-`unrotate_solution` pair use), apply the library
    # unrotation. With ω·T = 2π (true by construction here) it reduces to
    # `−conj(.)`:
    # `phase_to_potential(0, n·T) · conj(z) = exp(iπ) · conj(z) = −conj(z)`.
    # `−conj(.)` commutes with the magnitude-only activations used here
    # (identity, normalize_to_unit_circle, soft_normalize_to_unit_circle),
    # so applying it before vs after the activation gives the same final
    # phase; we apply it before, mirroring `unrotate_solution` which
    # derotates the raw potential.
    return -conj.(Z)
end

# Emit the Dirac state field: phase (after the activation) or, with Hill
# emission, Charged(phase, q(|Z|)).
function _dense_dirac_out(a::PhasorDense, Z::AbstractArray{<:Complex, 3}, params::LuxParams)
    # Skip normalization when the activation is normalize_to_unit_circle:
    # the function divides through a positive real (whether |z| or
    # √(|z|² + ε)), so complex_to_angle ∘ normalize_to_unit_circle
    # reduces to complex_to_angle on nonzero inputs, and both return 0
    # angle at z = 0.
    φ = a.activation === normalize_to_unit_circle ? complex_to_angle(Z) :
                                                     complex_to_angle(a.activation(Z))
    if _emits(a)
        # Hill emission: the wire carries q(|Z|) with the phase of Z.
        return _hill_emit(Z, params.log_theta, a.emit_n, a.learn_theta; phase = φ)
    end
    return φ
end

# ---- SpikingCall dispatch ----

function (a::PhasorDense)(x::SpikingCall, params::LuxParams, state::NamedTuple)
    current_call = CurrentCall(x)
    return a(current_call, params, state)
end

# ---- CurrentCall dispatch: continuous ODE mode ----
#
# Solves dz_c/dt = k_c · z_c + Σ_j W[c,j] · I_j(t)
# where k_c = λ_c + iω_c is the per-channel complex eigenvalue.
# This is the continuous-time equivalent of the discrete causal convolution
# used in the 3D complex/Phase dispatch paths.

function (a::PhasorDense)(x::CurrentCall, params::LuxParams, state::NamedTuple)
    # Split of concerns:
    #   a.spk_args  — dynamics (ω, T) for `k = λ + iω`.
    #   x.spk_args  — simulation-time concerns (solver, solver_args,
    #                 bias_current kernel, unrotate_solution,
    #                 solution_to_train, spiking_offset).
    spk_args = x.spk_args
    tspan = x.t_span

    sample_I = x.current.current_fn(Float32(tspan[1]))
    out_shape = ndims(sample_I) >= 2 ? (a.out_dims, size(sample_I)[2:end]...) : (a.out_dims,)
    u0 = similar(sample_I, ComplexF32, out_shape)
    ignore_derivatives() do
        u0 .= zero(ComplexF32)
    end

    ω_val = _get_omega(a)
    use_bias = a.use_bias && haskey(params, :bias_real)

    function dzdt(u, p, t)
        λ = -exp.(p.log_neg_lambda)
        k = ComplexF32.(λ .+ im .* ω_val)
        I_transformed = p.weight * x.current.current_fn(t)
        result = k .* u .+ I_transformed
        if use_bias
            bias_val = p.bias_real .+ 1im .* p.bias_imag
            result = result .+ bias_current(bias_val, t, x.current.offset, spk_args)
        end
        return result
    end

    sol = spiking_solve(dzdt, u0, tspan, spk_args; p = params)

    if a.return_type.type == :potential
        return sol, state
    end

    if a.return_type.type == :phase
        u = unrotate_solution(sol.u, sol.t, spk_args=spk_args, offset=x.current.offset)
        y = a.activation.(u)
        phase = complex_to_angle.(y)
        return phase, state
    elseif a.return_type.type == :current
        i_fn = t -> potential_to_current(sol(t), spk_args=spk_args)
        next_call = CurrentCall(LocalCurrent(i_fn, x.current.shape, x.current.offset + spiking_offset(spk_args)),
                                spk_args,
                                tspan)
        return next_call, state
    else # :spiking
        # Hill emission: each spike carries q(|u|/g), g mapping ODE amplitude
        # to Dirac units (see `_emit_gain`). Off → unit-charge train.
        charge_fn = _emits(a) ? _spike_charge_fn(params.log_theta, a.emit_n, spk_args) : nothing
        train = solution_to_train(sol, tspan, spk_args=spk_args, offset=x.current.offset,
                                  charge_fn=charge_fn)
        # If warmup trimmed/shifted the spike train, the downstream layer's
        # tspan must shrink by the same amount so its ODE integration window
        # matches the train's effective span. Otherwise the downstream layer
        # would integrate over a span where the input is empty after t = T·(L−w).
        w = spk_args.warmup_periods
        next_tspan = w > 0 ?
            (tspan[1], tspan[2] - Float32(w) * spk_args.t_period) :
            tspan
        next_call = SpikingCall(train, spk_args, next_tspan)
        return next_call, state
    end
end

###
### MultiModePhasorDense — SSM state expansion: M timescale-modes per channel
###

"""
    MultiModePhasorDense(in_dims => out_dims, n_modes, activation = normalize_to_unit_circle;
                         init_mode = :hippo, hippo_tau_max = nothing, hippo_tau_min = nothing,
                         use_bias = true, init_weight = glorot_uniform,
                         init_bias = default_bias, spk_args = SpikingArgs())

A [`PhasorDense`](@ref)-style diagonal-SSM layer with **`n_modes` complex modes
per output channel** — the S5/S4D "state expansion" knob. Each output channel `c`
carries `M = n_modes` internal modes with **distinct log-spaced time-constants**
`τ ∈ [hippo_tau_min, hippo_tau_max]` (all sharing the single carrier `ω = 2π`, the
shared-ω ideal), whose trajectories are combined by a **block-diagonal
complex mix-down** `C[c, m]` into one output per channel:

    state (out·M, L, B)  =  causal_conv_dirac(x, weight, λ(out·M), ω, T)
    y[c]                 =  Σ_m C[c, m] · state[c, m]              (block-diagonal C)

This decouples the SSM's temporal expressivity (number of timescales per channel)
from the output width — the linear-SSM analogue of increasing state size `N` while
keeping `D` fixed. `n_modes = 1` (with `C = 1`) reduces to the `PhasorDense` 3D
discrete path.

Only the **3D Phase discrete path** is implemented (the SSM path where modes
matter); the ODE / spiking dispatches are intentionally not provided.

# Arguments
- `in_dims => out_dims` — input / output channel widths.
- `n_modes::Int` — modes (distinct timescales) per output channel, `M`.

# Trainable parameters
- `weight` — `(out·M, in)` Float32, input → state (the SSM `B`).
- `log_neg_lambda` — `(out·M,)` Float32, per-mode decay `λ = -exp(·)` (the `A`).
- `C_real`, `C_imag` — `(out, M)` Float32, block-diagonal complex mix-down (`C`).
- `bias_real`, `bias_imag` — `(out,)` Float32 (when `use_bias`), post-mix-down
  complex offset (discrete-mode bias).
"""
struct MultiModePhasorDense <: Lux.AbstractLuxLayer
    in_dims::Int
    out_dims::Int
    n_modes::Int
    activation::Function
    use_bias::Bool
    init_weight::Function
    init_bias::Function
    init_mode::Symbol
    hippo_tau_max::Union{Float32, Nothing}
    hippo_tau_min::Union{Float32, Nothing}
    spk_args::SpikingArgs
end

function MultiModePhasorDense(shape::Pair{<:Integer,<:Integer}, n_modes::Integer,
                             activation = normalize_to_unit_circle;
                             init_mode::Symbol = :hippo,
                             hippo_tau_max::Union{Real, Nothing} = nothing,
                             hippo_tau_min::Union{Real, Nothing} = nothing,
                             use_bias::Bool = true,
                             init_weight = glorot_uniform,
                             init_bias = default_bias,
                             spk_args::SpikingArgs = SpikingArgs())
    n_modes >= 1 || throw(ArgumentError("n_modes must be ≥ 1, got $n_modes"))
    init_mode in (:default, :hippo) ||
        throw(ArgumentError("init_mode must be :default or :hippo (got :$init_mode)"))
    return MultiModePhasorDense(shape[1], shape[2], Int(n_modes), activation, use_bias,
                                init_weight, init_bias, init_mode,
                                hippo_tau_max === nothing ? nothing : Float32(hippo_tau_max),
                                hippo_tau_min === nothing ? nothing : Float32(hippo_tau_min),
                                spk_args)
end

# Per-mode λ init: M distinct log-spaced timescales, tiled across the `out`
# groups so the state channel ordering is [ (c=1: m=1..M), (c=2: m=1..M), … ]
# — matching `reshape(Z, M, out, …)` in the forward pass. For M=1 this reduces
# to the PhasorDense `_init_dynamics` spectrum so n_modes=1 matches PhasorDense.
function _init_dynamics(l::MultiModePhasorDense)
    M, out = l.n_modes, l.out_dims
    if M == 1
        base = l.init_mode == :hippo ?
            log.(-hippo_legs_diagonal(out; tau_max = l.hippo_tau_max, tau_min = l.hippo_tau_min)[1]) :
            fill(Float32(log(0.2)), out)
        return base
    end
    λ_modes, _ = hippo_legs_diagonal(M; tau_max = l.hippo_tau_max, tau_min = l.hippo_tau_min)
    lnl_mode = log.(-λ_modes)                       # (M,)
    return repeat(lnl_mode, outer = out)            # (out·M,), fastest index = mode
end

function Lux.initialparameters(rng::AbstractRNG, l::MultiModePhasorDense)
    M, out = l.n_modes, l.out_dims
    W = l.init_weight(rng, out * M, l.in_dims)
    log_neg_lambda = _init_dynamics(l)
    # Mix-down init = 1/M (average the modes); for M=1 this is 1 ⇒ PhasorDense.
    C_real = fill(1f0 / M, out, M)
    C_imag = zeros(Float32, out, M)
    params = (weight = W, log_neg_lambda = log_neg_lambda, C_real = C_real, C_imag = C_imag)
    if l.use_bias
        bias = l.init_bias(rng, (out,))
        params = merge(params, (bias_real = Float32.(real.(bias)),
                                bias_imag = Float32.(imag.(bias))))
    end
    return params
end

Lux.initialstates(::AbstractRNG, ::MultiModePhasorDense) = NamedTuple()

# ---- 3D Phase discrete path (the SSM path) ----
function (a::MultiModePhasorDense)(x::AbstractArray{<:Phase, 3}, params::LuxParams, state::NamedTuple)
    M, out = a.n_modes, a.out_dims
    λ = -exp.(params.log_neg_lambda)                 # (out·M,)
    ω = zero(λ) .+ period_to_angfreq(a.spk_args.t_period)
    T = a.spk_args.t_period
    L, B = size(x, 2), size(x, 3)

    Z = causal_conv_dirac(x, params.weight, λ, ω, T) # (out·M, L, B) complex
    Z = -conj.(Z)                                    # frame correction (see PhasorDense)

    Zr = reshape(Z, M, out, L, B)                    # mode index fastest
    C  = params.C_real .+ 1f0im .* params.C_imag     # (out, M)
    Cw = reshape(permutedims(C, (2, 1)), M, out, 1, 1)
    Y  = dropdims(sum(Cw .* Zr; dims = 1); dims = 1) # (out, L, B) complex

    if a.use_bias
        bias_val = params.bias_real .+ 1f0im .* params.bias_imag   # (out,)
        Y = Y .+ reshape(bias_val, out, 1, 1)
    end

    if a.activation === normalize_to_unit_circle
        return complex_to_angle(Y), state
    else
        return complex_to_angle(a.activation(Y)), state
    end
end

# ---- 2D Phase: wrap to 3D with L=1 ----
function (a::MultiModePhasorDense)(x::AbstractArray{<:Phase, 2}, params::LuxParams, state::NamedTuple)
    y3, st = a(reshape(x, size(x, 1), 1, size(x, 2)), params, state)
    return dropdims(y3, dims = 2), st
end

# ODE / spiking paths are out of scope for this layer (discrete SSM only).
(a::MultiModePhasorDense)(::Union{SpikingCall, CurrentCall}, ::LuxParams, ::NamedTuple) =
    error("MultiModePhasorDense implements only the 3D Phase discrete path; " *
          "the ODE/spiking dispatch is not defined.")

###
### PhasorResonant — Complex → Phase encoder (fixed ω, ZOH SSM)
###

"""
    PhasorResonant(in_dims => out_dims, activation = normalize_to_unit_circle;
                   spk_args = SpikingArgs(),
                   use_bias = false, init_weight = nothing,
                   init_bias = default_bias,
                   init_log_neg_lambda = log(0.1)) <: Lux.AbstractLuxLayer

Encoder layer that consumes a continuous complex-valued sequence and produces
a phase-valued sequence suitable for downstream phase-only layers
(`PhasorDense`, `Codebook`, attention, …).

Mathematically a per-channel resonate-and-fire SSM with **fixed** angular
frequencies `ω` and trainable decay `λ = -exp(log_neg_lambda)`. Each output
channel `c` integrates the weight-mixed input via the discrete-time
zero-order-hold recurrence

    z_c[n+1] = exp(k_c) · z_c[n] + B_c · I_c[n],    k_c = λ_c + i · ω_c

precomputed once as the impulse-response kernel
`K_c[n] = exp(k_c·n) · (exp(k_c) − 1)/k_c` and applied via [`causal_conv`](@ref).
The output is then projected to the unit circle and converted to phase via
`complex_to_angle`.

This layer is the **single-frequency, multi-timescale** sibling of
[`ResonantSTFT`](@ref). All `out_dims` resonators share one carrier
frequency `ω` (so their output phases remain commensurable for downstream
phase-locked operations), but each can have its own decay rate `λ` —
giving a multi-timescale memory bank without breaking phase invariance.
Use `ResonantSTFT` when channel-dependent ω is genuinely the goal (e.g.
trainable frequency decomposition); use `PhasorResonant` everywhere else.

# Arguments
- `in_dims => out_dims`: input feature count → number of resonators.
- `activation`: applied to the complex membrane potential before
  `complex_to_angle`. Default `normalize_to_unit_circle` (which is then
  short-circuited because angle is magnitude-independent).
- `spk_args::SpikingArgs`: shared dynamics. The carrier frequency is
  derived as `ω = period_to_angfreq(spk_args.t_period) = 2π/t_period`
  (`2π` for the default `t_period = 1`). Constant across channels: the
  shared-ω ideal that keeps output phases commensurable with downstream
  layers (see `docs/devices.md` for device frequency spread).
- `use_bias`: optional complex bias treated as a **constant complex
  current** (continuous-signal / ZOH semantics). Per-period
  contribution is `b · B · G[c, m]` where `B = (exp(k·T)−1)/k` is the
  same ZOH input gain `phasor_kernel` applies to the signal —
  contrast with `PhasorDense`'s 3D Phase Dirac dispatch, which
  interprets bias as a phantom spike with `arg(b)` timing. See
  `docs/three_view_mismatch_analysis.md` §4.3.
- `init_weight`: weight init `(rng, out, in) -> Matrix`. Default
  `glorot_uniform`.
- `init_bias`: bias init `(rng, dims) -> ComplexF32 array`. Default
  `default_bias`.
- `init_log_neg_lambda`: initial value(s) for `log_neg_lambda`. Pass a
  `Real` for a uniform decay across all channels, or an
  `AbstractVector` of length `out_dims` for a multi-timescale spread
  (e.g. `log.(-hippo_legs_diagonal(out_dims)[1])`).

# Parameters
- `weight` — `(out_dims, in_dims)` Float32.
- `log_neg_lambda` — `(out_dims,)` Float32 (trainable per-channel decay).
- `bias_real`, `bias_imag` — `(out_dims,)` Float32 (when `use_bias=true`).

# State
Empty — `ω` and `T` are derived on demand from `spk_args.t_period`.

# Forward
- 3D Complex `(C_in, L, B)` → 3D Phase `(out_dims, L, B)`.

See also: [`ResonantSTFT`](@ref) (per-channel trainable ω for frequency
decomposition), [`PhasorDense`](@ref) (downstream phase-only layer),
[`phasor_kernel`](@ref), [`causal_conv`](@ref).
"""
struct PhasorResonant <: Lux.AbstractLuxLayer
    in_dims::Int
    out_dims::Int
    activation::Function
    use_bias::Bool
    init_weight::Function
    init_bias::Function
    init_log_neg_lambda::Vector{Float32}    # per-channel; allows multi-timescale spread
    spk_args::SpikingArgs                    # ω and T derived from spk_args.t_period
end

function PhasorResonant(shape::Pair{<:Integer,<:Integer},
                        activation = normalize_to_unit_circle;
                        use_bias::Bool = false,
                        init_weight = nothing,
                        init_bias = default_bias,
                        init_log_neg_lambda = log(0.1),
                        spk_args::SpikingArgs = SpikingArgs())
    if init_weight === nothing
        init_weight = glorot_uniform
    end
    out = shape[2]
    lnl_vec = if init_log_neg_lambda isa Real
        fill(Float32(init_log_neg_lambda), out)
    else
        @assert length(init_log_neg_lambda) == out "init_log_neg_lambda must have length $(out), got $(length(init_log_neg_lambda))"
        Float32.(collect(init_log_neg_lambda))
    end
    return PhasorResonant(shape[1], out, activation, use_bias,
                          init_weight, init_bias, lnl_vec, spk_args)
end

function Lux.initialparameters(rng::AbstractRNG, l::PhasorResonant)
    W = l.init_weight(rng, l.out_dims, l.in_dims)
    parameters = (weight = W, log_neg_lambda = copy(l.init_log_neg_lambda))
    if l.use_bias
        bias = l.init_bias(rng, (l.out_dims,))
        parameters = merge(parameters, (bias_real = Float32.(real.(bias)),
                                         bias_imag = Float32.(imag.(bias))))
    end
    return parameters
end

Lux.initialstates(::AbstractRNG, ::PhasorResonant) = NamedTuple()

function Lux.parameterlength(l::PhasorResonant)
    n = l.out_dims * l.in_dims + l.out_dims  # weight + log_neg_lambda
    if l.use_bias
        n += 2 * l.out_dims
    end
    return n
end

function (a::PhasorResonant)(x::AbstractArray{<:Complex, 3}, ps::LuxParams, st::NamedTuple)
    C_in, L, B = size(x)

    λ = -exp.(ps.log_neg_lambda)
    # Shared carrier ω for every channel — phase-locked by construction.
    # Derived from spk_args.t_period; broadcast on the same device as λ
    # via `zero(λ) .+ scalar` so GPU parameters get a CuArray ω without
    # explicit device tracking.
    ω = zero(λ) .+ period_to_angfreq(a.spk_args.t_period)
    T = a.spk_args.t_period

    K = phasor_kernel(λ, ω, T, L)

    xr = reshape(x, C_in, L * B)
    Hr = complex.(ps.weight * real.(xr), ps.weight * imag.(xr))
    H  = reshape(Hr, a.out_dims, L, B)

    Z = causal_conv(K, H)

    if a.use_bias
        # Continuous-current bias semantics (docs/three_view_mismatch_analysis.md
        # §4.3): `b` is a constant complex current added to the input current
        # at every period. Under ZOH, the recurrence z[n+1] = A·z[n] + B·H[n]
        # with H[n] += b gives the closed-form bias contribution
        #     Z_bias[c, m] = b[c] · B_c · G[c, m] = b[c] · (A_c^(m+1) − 1)/k_c
        # — the same `B = (exp(k·T)−1)/k` ZOH input gain that `phasor_kernel`
        # applies to the signal. Without the `B` factor the bias is wrong by
        # ~|k|/|A−1| ≈ 50× in magnitude and ~arg(B) ≈ 0.01·π in phase
        # at default decay (λ = −0.2, ω = 2π, T = 1).
        bias_val = ps.bias_real .+ 1.0f0im .* ps.bias_imag                   # (C_out,)
        k_c   = ComplexF32.(λ .+ 1im .* ω)                                   # (C_out,)
        B_gain = (exp.(k_c .* T) .- 1f0) ./ k_c                              # (C_out,) ZOH input gain
        b_eff = B_gain .* bias_val                                           # (C_out,)
        G = bias_kernel_accumulation(λ, ω, T, L)                             # (C_out, L)
        Z = Z .+ reshape(b_eff, :, 1, 1) .* reshape(G, size(G, 1), size(G, 2), 1)
    end

    # complex_to_angle is magnitude-independent, so when the activation is
    # the angle-preserving normalize_to_unit_circle we can skip it.
    if a.activation === normalize_to_unit_circle
        return complex_to_angle(Z), st
    else
        Y = a.activation(Z)
        return complex_to_angle(Y), st
    end
end

###
### ResonantSTFT — Trainable Frequency Decomposition
###

"""
    ResonantSTFT <: Lux.AbstractLuxLayer

Multi-compartment neuron layer that performs trainable frequency decomposition
(STFT) on complex phasor input sequences, then re-encodes the result at a
uniform carrier frequency for downstream synchronized layers.

Each frequency channel acts as a two-compartment neuron:
- **Signal compartment**: driven by weighted input, evolves at trainable `(λ, ω)`
- **Reference compartment**: free-running at the same `(λ, ω)`, analytically known

The invariant phase — the difference between signal and reference — represents
the input's spectral content at frequency `ω`. This is re-encoded at the
downstream carrier `ω_out = period_to_angfreq(spk_args.t_period)` via
frequency-shift modulation:

    z_out[n] = z_sig[n] * exp(i * (ω_out - ω_f) * n * Δt)

Dispatches on input dimensionality (3D only — STFT is inherently temporal):
- 3D complex `(C, L, B)` → weight + causal_conv + freq_shift + activation
- 3D Phase `(C, L, B)` → causal_conv_dirac + freq_shift + derotation
  (`−conj(·)` at the downstream `omega_out` carrier) + activation +
  complex_to_angle. The Phase output is in the static phase frame,
  matching the convention of downstream `PhasorDense` layers and the
  ODE-via-`unrotate_solution` pair. See
  `docs/three_view_mismatch_analysis.md` §4.1 for the rationale.

# Activation modes

The post-`_freq_shift` complex output `Z` is mapped to the unit circle via
one of two modes, selected at construction:

- **Trainable SLERP (default, `activation = nothing`)** — applies
  `soft_normalize_to_unit_circle(Z, r_lo, r_hi)` using per-channel trainable
  thresholds. The thresholds live in the layer's parameters as
  `log_r_lo, log_r_gap` (vectors of length `n_freqs`), with the
  positivity-preserving parameterization

      r_lo = exp(log_r_lo),     r_hi = r_lo + exp(log_r_gap)

  so `r_hi > r_lo > 0` is preserved by construction. The SLERP gate
  collapses sub-threshold channels to the silent reference `1 + 0im` and
  passes through phase on resonant channels, with a sigmoid blend in the
  transition. See `soft_normalize_to_unit_circle`.

- **Legacy fixed activation (`activation::Function` passed positionally)** —
  applies the supplied function to `Z` with no trainable threshold params.
  Used by tests that need raw complex output (`identity`) or fixed
  normalization (`normalize_to_unit_circle`).

# Fields
- `in_dims::Int`: Input feature dimension
- `n_freqs::Int`: Number of frequency analysis channels (output dimension)
- `activation::Union{Nothing, Function}`: `nothing` ⇒ trainable SLERP;
  otherwise a Complex → Complex function applied to `Z` (legacy path).
- `use_bias::Bool`: Whether to apply complex bias. Bias semantics
  differ between the two dispatches:
    - 3D Complex (continuous-signal / ZOH): `b` is a constant complex
      current, accumulated as `b · B · G[c, m]` with the ZOH input
      gain `B = (exp(k·T)−1)/k`.
    - 3D Phase (Dirac): `b` is a phantom spike with timing
      `t_s = phase_to_time(arg(b))`, accumulated as
      `|b|·exp(k·dt(b)) · G[c, m]`.
  See `docs/three_view_mismatch_analysis.md` §3 and §4.3.
- `init_weight::Function`: Weight initializer `(rng, out, in) -> Matrix`
- `init_bias::Function`: Bias initializer `(rng, dims) -> ComplexF32 array`
- `omega_lo::Float32`: Lower bound for omega initialization
- `omega_hi::Float32`: Upper bound for omega initialization
- `spk_args::SpikingArgs`: Shared dynamics. Downstream carrier frequency
  is derived as `ω_out = period_to_angfreq(spk_args.t_period)`, and the
  sample period `T = spk_args.t_period` is used in `phasor_kernel`,
  `causal_conv_dirac`, `bias_kernel_accumulation`, and `_freq_shift`.
- `init_log_neg_lambda::Float32`: Initial value used to fill `log_neg_lambda`
  for every channel (default `log(0.1)` ⇒ `λ = -0.1`). Override at long
  sequence lengths `L` where `λ · L < log(eps(Float32)) ≈ -88` would cause
  `phasor_kernel` to underflow.
- `init_r_lo::Float32`, `init_r_hi::Float32`: Initial SLERP thresholds when
  trainable SLERP is active. Ignored when `activation` is a `Function`.

# State
Empty — `ω_out` and `T` are derived on demand from `spk_args.t_period`.

See also: [`PhasorDense`](@ref), [`soft_normalize_to_unit_circle`](@ref)
"""
struct ResonantSTFT <: Lux.AbstractLuxLayer
    in_dims::Int
    n_freqs::Int
    activation::Union{Nothing, Function}
    use_bias::Bool
    init_weight::Function
    init_bias::Function
    omega_lo::Float32
    omega_hi::Float32
    init_log_neg_lambda::Float32
    init_r_lo::Float32
    init_r_hi::Float32
    spk_args::SpikingArgs       # downstream ω_out and sample T derived from t_period
end

function ResonantSTFT(shape::Pair{<:Integer,<:Integer},
                    activation::Union{Nothing, Function} = nothing;
                    use_bias::Bool = false,
                    init_weight = nothing,
                    init_bias = default_bias,
                    omega_lo::Real = 0.2f0,
                    omega_hi::Real = 2.5f0,
                    init_log_neg_lambda::Real = log(0.1),
                    init_r_lo::Real = 0.1f0,
                    init_r_hi::Real = 0.6f0,
                    spk_args::SpikingArgs = SpikingArgs())
    if init_weight === nothing
        init_weight = glorot_uniform
    end
    init_r_hi > init_r_lo > 0 || throw(ArgumentError(
        "ResonantSTFT requires 0 < init_r_lo < init_r_hi (got $init_r_lo, $init_r_hi)"))
    return ResonantSTFT(shape[1], shape[2],
                      activation,
                      use_bias,
                      init_weight,
                      init_bias,
                      Float32(omega_lo),
                      Float32(omega_hi),
                      Float32(init_log_neg_lambda),
                      Float32(init_r_lo),
                      Float32(init_r_hi),
                      spk_args)
end

# Frequency-shift modulation: re-encode from per-channel omega to uniform omega_out
function _freq_shift(Z::AbstractArray{<:Complex, 3},
                     omega::AbstractVector,
                     omega_out::Real,
                     Δt::Real)
    n_freqs, L, B = size(Z)
    Δω = Float32(omega_out) .- omega                        # (n_freqs,)
    ns_cpu = Float32.(0:L-1)
    ns = reshape(typeof(omega)(ns_cpu), 1, L)               # (1, L), GPU-safe
    shift = exp.(1.0f0im .* Δω .* Float32(Δt) .* ns)       # (n_freqs, L)
    return Z .* reshape(shift, n_freqs, L, 1)               # (n_freqs, L, B)
end

function Lux.initialparameters(rng::AbstractRNG, l::ResonantSTFT)
    W = l.init_weight(rng, l.n_freqs, l.in_dims)
    log_neg_lambda = fill(l.init_log_neg_lambda, l.n_freqs)
    omega = Float32.(collect(range(l.omega_lo, l.omega_hi; length=l.n_freqs)))

    parameters = (weight = W, log_neg_lambda = log_neg_lambda, omega = omega)

    if l.use_bias
        bias = l.init_bias(rng, (l.n_freqs,))
        parameters = merge(parameters, (bias_real = Float32.(real.(bias)),
                                         bias_imag = Float32.(imag.(bias))))
    end

    if l.activation === nothing
        # Trainable SLERP thresholds; positivity-preserving via
        # r_lo = exp(log_r_lo), r_hi = r_lo + exp(log_r_gap).
        log_r_lo  = fill(Float32(log(l.init_r_lo)), l.n_freqs)
        log_r_gap = fill(Float32(log(l.init_r_hi - l.init_r_lo)), l.n_freqs)
        parameters = merge(parameters, (log_r_lo = log_r_lo, log_r_gap = log_r_gap))
    end

    return parameters
end

Lux.initialstates(::AbstractRNG, ::ResonantSTFT) = NamedTuple()

function Lux.parameterlength(l::ResonantSTFT)
    n = l.n_freqs * l.in_dims + l.n_freqs + l.n_freqs  # weight + log_neg_lambda + omega
    if l.use_bias
        n += 2 * l.n_freqs
    end
    if l.activation === nothing
        n += 2 * l.n_freqs                              # log_r_lo + log_r_gap
    end
    return n
end

# Apply the trainable-SLERP activation given the layer params reshape-broadcasted
# over the (n_freqs, L, B) output. Kept inline so both dispatches stay terse.
@inline function _apply_trainable_slerp(Z::AbstractArray{<:Complex, 3}, params)
    n = size(Z, 1)
    r_lo = exp.(reshape(params.log_r_lo, n, 1, 1))
    r_hi = r_lo .+ exp.(reshape(params.log_r_gap, n, 1, 1))
    return soft_normalize_to_unit_circle(Z, r_lo, r_hi)
end

# ---- 3D Complex dispatch ----

function (a::ResonantSTFT)(x::AbstractArray{<:Complex, 3}, params::LuxParams, state::NamedTuple)
    C_in, L, B = size(x)

    λ = -exp.(params.log_neg_lambda)
    ω = params.omega
    T = a.spk_args.t_period
    ω_out = period_to_angfreq(a.spk_args.t_period)

    # Build impulse-response kernel for each frequency channel
    K = phasor_kernel(λ, ω, T, L)

    # Weight mixing: project input channels to frequency channels
    xr = reshape(x, C_in, L * B)
    Hr = complex.(params.weight * real.(xr), params.weight * imag.(xr))
    H = reshape(Hr, a.n_freqs, L, B)

    # Temporal integration via causal convolution
    Z_sig = causal_conv(K, H)

    # Continuous-current bias semantics (docs/three_view_mismatch_analysis.md
    # §4.3) — same as PhasorResonant's 3D Complex dispatch. Bias is a
    # constant complex current per frequency channel; the ZOH input gain
    # `B = (exp(k·T)−1)/k` must be applied before the per-period
    # accumulator, matching the gain `phasor_kernel` applies to the signal.
    # `_freq_shift` below is a phase modulation that commutes with the
    # bias addition, so this lands the bias correctly at the downstream
    # carrier `ω_out` along with the signal.
    if a.use_bias
        bias_val = params.bias_real .+ 1.0f0im .* params.bias_imag           # (n_freqs,)
        k_c   = ComplexF32.(λ .+ 1im .* ω)                                   # (n_freqs,)
        B_gain = (exp.(k_c .* T) .- 1f0) ./ k_c                              # (n_freqs,)
        b_eff = B_gain .* bias_val                                           # (n_freqs,)
        G = bias_kernel_accumulation(λ, ω, T, L)                             # (n_freqs, L)
        Z_sig = Z_sig .+ reshape(b_eff, :, 1, 1) .* reshape(G, size(G, 1), size(G, 2), 1)
    end

    # Frequency shift: re-encode at downstream carrier ω_out
    Z = _freq_shift(Z_sig, ω, ω_out, T)

    Y = a.activation === nothing ? _apply_trainable_slerp(Z, params) : a.activation(Z)
    return Y, state
end

# ---- 3D Phase dispatch ----

function (a::ResonantSTFT)(x::AbstractArray{<:Phase, 3}, params::LuxParams, state::NamedTuple)
    λ = -exp.(params.log_neg_lambda)
    ω = params.omega
    T = a.spk_args.t_period
    ω_out = period_to_angfreq(a.spk_args.t_period)
    L = size(x, 2)

    # Dirac discretization: causal convolution on phase inputs
    Z_sig = causal_conv_dirac(x, params.weight, λ, ω, T)

    if a.use_bias
        # Same spike-time bias encoding as PhasorDense._forward_3d_dirac:
        # interpret bias `b` as a phantom spike at
        # `t_s = phase_to_time(arg(b))` with magnitude `|b|`, integrated
        # by each frequency channel's own (λ_f, ω_f) for the remaining
        # `dt(b) = T·(0.5 − arg(b)/π/2)`. See
        # `docs/three_view_mismatch_analysis.md`.
        bias_val = params.bias_real .+ 1.0f0im .* params.bias_imag
        bphase = angle.(bias_val) ./ Float32(π)
        dt_b = _spike_dt(bphase, T)
        k_c  = ComplexF32.(λ .+ 1im .* ω)
        b_eff = abs.(bias_val) .* exp.(k_c .* dt_b)
        G = bias_kernel_accumulation(λ, ω, T, L)
        Z_sig = Z_sig .+ reshape(b_eff, :, 1, 1) .* reshape(G, size(G, 1), size(G, 2), 1)
    end

    # Frequency shift: re-encode at downstream carrier ω_out
    Z = _freq_shift(Z_sig, ω, ω_out, T)

    # Frame correction (docs/three_view_mismatch_analysis.md §4.1):
    # match the static phase frame used by the downstream phase-locked
    # layers and the 2D Phase MLP. After `_freq_shift`, the carrier is
    # `ω_out = 2π/T`, so `ω_out · T = 2π` by construction — the library
    # unrotation reduces to `−conj(.)`. Same rationale as
    # `PhasorDense._forward_3d_dirac` — see that function for the full
    # commentary.
    Z = -conj.(Z)

    if a.activation === nothing
        Y = _apply_trainable_slerp(Z, params)
        return complex_to_angle(Y), state
    elseif a.activation === normalize_to_unit_circle
        return complex_to_angle(Z), state
    else
        Y = a.activation(Z)
        return complex_to_angle(Y), state
    end
end

# ---- Continuous-time dispatch: per-channel-ω resonator bank ----
#
# Solves the resonator ODE dz_c/dt = k_c·z_c + (W·I)_c(t) [+ bias_c] with
# PER-CHANNEL k_c = λ_c + iω_c (ω_c = params.omega — the per-channel-ω exception
# to the shared-carrier rule, same as the discrete ResonantSTFT), driven by the
# continuous input current `x.current.current_fn(t)`, then samples at period
# boundaries and applies `_freq_shift` (re-encode to the shared carrier ω_out) +
# activation — matching the discrete Complex-3D dispatch's tail (no −conj; that
# frame correction is Phase-3D/Dirac-only). The discrete `causal_conv` path is the
# ZOH-exact discretization of this ODE at dt = t_period, so this reproduces it as
# the solver step shrinks (validated in phasor_torch julia_parity P1/P2). Wrap a
# raw waveform with `waveform_currentcall` to obtain the input `CurrentCall`.
function (a::ResonantSTFT)(x::CurrentCall, params::LuxParams, state::NamedTuple)
    spk_args = x.spk_args                       # simulation concerns (solver, dt)
    tspan = x.t_span
    T = a.spk_args.t_period                     # dynamics carrier source
    ω = params.omega                            # per-channel ω
    ω_out = period_to_angfreq(T)
    use_bias = a.use_bias && haskey(params, :bias_real)

    sample_I = x.current.current_fn(Float32(tspan[1]))
    out_shape = ndims(sample_I) >= 2 ? (a.n_freqs, size(sample_I)[2:end]...) : (a.n_freqs,)
    u0 = similar(sample_I, ComplexF32, out_shape)
    ignore_derivatives() do
        u0 .= zero(ComplexF32)
    end

    function dzdt(u, p, t)
        k = ComplexF32.(-exp.(p.log_neg_lambda) .+ im .* p.omega)   # per-channel
        result = k .* u .+ p.weight * x.current.current_fn(t)
        if use_bias
            # Constant complex bias current; integrating it reproduces the
            # discrete ZOH `bias_kernel_accumulation` gain.
            result = result .+ (p.bias_real .+ 1.0f0im .* p.bias_imag)
        end
        return result
    end

    sol = spiking_solve(dzdt, u0, tspan, spk_args; p = params)

    # Sample at the L period boundaries → (n_freqs, L, B), matching the discrete
    # Complex-3D output before the external downsample. Use `stack` (not
    # `cat(...)`) to avoid splatting L arrays — L can be O(1e4) for audio, which
    # overflows the stack.
    L = round(Int, (tspan[2] - tspan[1]) / T)
    sample_times = Float32.(tspan[1] .+ (1:L) .* T)
    samples = [sol(t) for t in sample_times]          # L × (n_freqs, B)
    Z_sig = stack(samples; dims = 2)                  # (n_freqs, L, B)

    Z = _freq_shift(Z_sig, ω, ω_out, T)
    Y = a.activation === nothing ? _apply_trainable_slerp(Z, params) : a.activation(Z)
    return Y, state
end

"""
    waveform_currentcall(x, spk_args; offset=0) -> CurrentCall

Wrap a sampled complex waveform `x` (C_in × L × B, samples spaced `t_period`
apart in the resonator's kernel time) as a `CurrentCall` for the continuous
[`ResonantSTFT`](@ref) dispatch. The input current is held zero-order (ZOH) over
each period — sample `n` drives the interval `((n−1)·T, n·T]` — so the ODE at the
period grid matches the discrete `causal_conv` ZOH discretization. Use a finer
`spk_args.solver_args[:dt]` for the genuinely-continuous (sub-period) response.
"""
function waveform_currentcall(x::AbstractArray{<:Complex, 3}, spk_args::SpikingArgs;
                              offset::Real = 0.0f0)
    C, L, B = size(x)
    T = spk_args.t_period
    current_fn = t -> begin
        n = clamp(ceil(Int, Float32(t) / T), 1, L)
        x[:, n, :]
    end
    tspan = (0.0f0, Float32(L) * T)
    return CurrentCall(LocalCurrent(current_fn, (C, B), Float32(offset)), spk_args, tspan)
end

###
### Convolutional Phasor Layer
###

"""
    PhasorConv <: Lux.AbstractLuxLayer

A convolutional layer for phase-valued and spiking neural networks.
Flat structure with per-channel oscillator dynamics, matching PhasorDense.

# Fields
- `_conv`: Internal Conv layer for convolution mechanics
- `activation::Function`: Normalization function (Complex → Complex)
- `use_bias::Bool`: Whether to apply complex bias
- `init_bias::Function`: Bias initializer
- `init_mode::Symbol`: Dynamics initialization (`:default` or `:hippo`)
- `return_type::SolutionType`: Output format for spiking inputs
- `init_log_neg_lambda::Union{Float32, Nothing}`: Optional uniform override
  for `log_neg_lambda`; semantics match [`PhasorDense`](@ref).

# Parameters
- `weight` — Conv weight tensor
- `log_neg_lambda` — `(out_chs,)` per-channel decay
- `bias_real`, `bias_imag` — bias (when `use_bias=true`)

# State
- `_conv` — internal Conv layer state.

`ω` and `T` are derived on demand from `spk_args.t_period` via
[`period_to_angfreq`](@ref); shared across all output channels (the
shared-ω ideal). See [`PhasorDense`](@ref) for the full rationale.

!!! note "Discrete vs ODE behavior"
    Unlike [`PhasorDense`](@ref), `PhasorConv`'s discrete path does **not**
    unroll the SSM kernel over time. The complex dispatch is a single linear
    step, `conv(real(x)) + i·conv(imag(x)) + bias`; the Phase dispatch wraps
    that core (`angle_to_complex` → complex step → activation →
    `complex_to_angle`). Per-channel `λ` (`log_neg_lambda`) is consumed only
    in the `CurrentCall` ODE path (`dz/dt = k·z + W·I(t)`). Bringing the
    discrete path in line with `PhasorDense`'s temporal SSM convolution
    (a `causal_conv` over the phasor kernel) is open work.
"""
struct PhasorConv <: Lux.AbstractLuxLayer
    _conv  # Internal Conv for forward pass mechanics
    activation::Function
    use_bias::Bool
    init_bias::Function
    init_mode::Symbol
    return_type::SolutionType
    init_log_neg_lambda::Union{Float32, Nothing}
    spk_args::SpikingArgs
end

function PhasorConv(k::Tuple{Vararg{Integer}}, chs::Pair{<:Integer,<:Integer}, activation = normalize_to_unit_circle;
                    return_type::SolutionType = SolutionType(:spiking),
                    init_bias = default_bias,
                    use_bias::Bool = true,
                    init_mode::Symbol = :default,
                    init_log_neg_lambda::Union{Real, Nothing} = nothing,
                    spk_args::SpikingArgs = SpikingArgs(),
                    kwargs...)
    conv = Conv(k, chs, identity; use_bias=false, kwargs...)
    init_mode in (:default, :hippo) ||
        throw(ArgumentError("init_mode must be :default or :hippo (got :$init_mode). " *
                            "The :uniform mode was removed because it spread ω across " *
                            "channels; the ideal layers share one ω, and device frequency " *
                            "spread is modelled separately (docs/devices.md)."))
    return PhasorConv(conv,
                      activation,
                      use_bias,
                      init_bias,
                      init_mode,
                      return_type,
                      init_log_neg_lambda === nothing ? nothing : Float32(init_log_neg_lambda),
                      spk_args)
end

# Helper to get output channels
_out_chs(l::PhasorConv) = l._conv.out_chs

# Per-mode log_neg_lambda initializer. ω is derived from spk_args.t_period
# at call sites (see `_get_omega`).
function _init_conv_dynamics(l::PhasorConv)
    n = _out_chs(l)
    if l.init_mode == :hippo
        λ_init, _ = hippo_legs_diagonal(n)
        return l.init_log_neg_lambda === nothing ?
            log.(-λ_init) : fill(l.init_log_neg_lambda, n)
    else  # :default
        ll = l.init_log_neg_lambda === nothing ? Float32(log(0.2)) : l.init_log_neg_lambda
        return fill(ll, n)
    end
end

function Lux.initialparameters(rng::AbstractRNG, l::PhasorConv)
    conv_ps = Lux.initialparameters(rng, l._conv)
    log_neg_lambda = _init_conv_dynamics(l)

    parameters = (weight = conv_ps.weight, log_neg_lambda = log_neg_lambda)

    if l.use_bias
        n = _out_chs(l)
        bias_dims = ([1 for _ in 1:length(size(conv_ps.weight))-2]..., n)
        bias = l.init_bias(rng, bias_dims)
        parameters = merge(parameters, (bias_real = Float32.(real.(bias)),
                                         bias_imag = Float32.(imag.(bias))))
    end

    return parameters
end

function Lux.initialstates(rng::AbstractRNG, l::PhasorConv)
    conv_st = Lux.initialstates(rng, l._conv)
    return (_conv = conv_st,)
end

_get_omega(l::PhasorConv) = period_to_angfreq(l.spk_args.t_period)

# ---- Complex dispatch ----

function (pc::PhasorConv)(x::AbstractArray{<:Complex}, ps::LuxParams, st::NamedTuple)
    conv_ps = (weight = ps.weight,)
    conv_st = haskey(st, :_conv) ? st._conv : NamedTuple()
    y_real, _ = pc._conv(real.(x), conv_ps, conv_st)
    y_imag, _ = pc._conv(imag.(x), conv_ps, conv_st)
    y = y_real .+ 1.0f0im .* y_imag

    if pc.use_bias
        bias_val = ps.bias_real .+ 1.0f0im .* ps.bias_imag
        y = y .+ bias_val
    end

    return y, st
end

# ---- Phase dispatch ----

function (pc::PhasorConv)(x::AbstractArray{<:Phase}, ps::LuxParams, st::NamedTuple)
    xz = angle_to_complex(x)
    y, st_new = pc(xz, ps, st)
    y_normalized = pc.activation(y)
    y_phase = complex_to_angle(y_normalized)
    return y_phase, st_new
end

# ---- Spiking dispatch ----

function (a::PhasorConv)(x::SpikingCall, params::LuxParams, state::NamedTuple)
    current_call = CurrentCall(x)
    return a(current_call, params, state)
end

function (a::PhasorConv)(x::CurrentCall, params::LuxParams, state::NamedTuple)
    # Split of concerns:
    #   a.spk_args  — dynamics (ω) for `k = λ + iω`.
    #   x.spk_args  — simulation-time concerns (solver, solver_args,
    #                 unrotate_solution, solution_to_train).
    spk_args = x.spk_args
    tspan = x.t_span

    # Compute output shape by running conv on a sample
    conv_ps = (weight = params.weight,)
    conv_st = haskey(state, :_conv) ? state._conv : NamedTuple()
    sample_out, _ = a._conv(x.current.current_fn(Float32(tspan[1])), conv_ps, conv_st)
    u0 = similar(sample_out, ComplexF32)
    ignore_derivatives() do
        u0 .= zero(ComplexF32)
    end

    ω_val = _get_omega(a)
    use_bias = a.use_bias && haskey(params, :bias_real)

    function dzdt(u, p, t)
        λ = -exp.(p.log_neg_lambda)
        k = ComplexF32.(λ .+ im .* ω_val)
        # Reshape k for conv broadcasting: (1...1, out_chs, 1)
        k_shaped = reshape(k, [1 for _ in 1:ndims(u)-2]..., length(k), 1)
        conv_p = (weight = p.weight,)
        I_transformed, _ = a._conv(x.current.current_fn(t), conv_p, conv_st)
        result = k_shaped .* u .+ I_transformed
        if use_bias
            bias_val = p.bias_real .+ 1im .* p.bias_imag
            # bias_val is shaped for conv broadcasting
            result = result .+ bias_val
        end
        return result
    end

    sol = spiking_solve(dzdt, u0, tspan, spk_args; p = params)

    if a.return_type.type == :phase
        u = unrotate_solution(sol.u, sol.t, spk_args=spk_args, offset=x.current.offset)
        y = a.activation.(u)
        phase = complex_to_angle.(y)
        return phase, state
    elseif a.return_type.type == :potential
        return sol, state
    elseif a.return_type.type == :current
        i_fn = t -> potential_to_current(sol(t), spk_args=spk_args)
        next_call = CurrentCall(LocalCurrent(i_fn, x.current.shape, x.current.offset + spiking_offset(spk_args)),
                                spk_args,
                                tspan)
        return next_call, state
    else #spiking
        train = solution_to_train(sol, tspan, spk_args=spk_args, offset=x.current.offset)
        next_call = SpikingCall(train, spk_args, tspan)
        return next_call, state
    end
end

###
### Codebook layer - converts a vector to a value of similarities
###

"""
    Codebook(d => n; init_mode = :random) <: LuxCore.AbstractLuxLayer

Layer that holds `n` fixed `d`-dimensional phase codes and returns
similarities with its input.

# Arguments
- `d => n`: input feature dimension `d` paired with number of codes `n`.
- `init_mode::Symbol`: how the codebook is initialized.
    - `:random` (default) — i.i.d. uniform phases via [`random_symbols`](@ref).
      Pairwise similarities have standard deviation `O(1/√d)`; reliable
      separation only when `d` is large relative to `n`.
    - `:orthogonal` — DFT-shifted codes via [`orthogonal_codes`](@ref).
      Pairwise similarities are exactly zero when `d` is divisible by `n`,
      and bounded by `O(n/d)` otherwise. Requires `n ≤ d`. Useful when
      `d` is small enough that random initialization may not give enough
      separation between classes.

# Fields
- `dims::Pair{Int,Int}`: `d => n`.
- `init_mode::Symbol`: `:random` or `:orthogonal`.

# State
- `codes::Array{Phase, 2}` of shape `(d, n)` — fixed after initialization
  (non-trainable).

# Forward Pass
- Phase inputs: returns `similarity_outer(input, codes)`.
- Spiking inputs: converts codes to currents and returns temporal
  similarity.

See also: [`similarity_outer`](@ref), [`orthogonal_codes`](@ref),
[`random_symbols`](@ref).
"""
struct Codebook <: LuxCore.AbstractLuxLayer
    dims
    init_mode::Symbol
end

function Codebook(x::Pair{<:Int, <:Int}; init_mode::Symbol = :random)
    init_mode in (:random, :orthogonal) || throw(ArgumentError(
        "Codebook init_mode must be :random or :orthogonal, got :$init_mode"))
    return Codebook(x, init_mode)
end

function Base.show(io::IO, cb::Codebook)
    print(io, "Codebook($(cb.dims); init_mode=:$(cb.init_mode))")
end

function Lux.initialparameters(rng::AbstractRNG, cb::Codebook)
    return NamedTuple()
end

function Lux.initialstates(rng::AbstractRNG, cb::Codebook)
    d, n = cb.dims
    codes = cb.init_mode === :orthogonal ?
        orthogonal_codes(rng, d, n) :
        random_symbols(rng, (d, n))
    return (codes = codes,)
end

function (cb::Codebook)(x::AbstractArray{<:Phase}, params::LuxParams, state::NamedTuple)
    return similarity_outer(x, state.codes), state
end

function (cb::Codebook)(x::SpikingCall, params::LuxParams, state::NamedTuple)
    current_call = CurrentCall(x)
    return cb(current_call, params, state)
end

function (cb::Codebook)(x::CurrentCall, params::LuxParams, state::NamedTuple)
    code_currents = phase_to_current(state.codes, spk_args=x.spk_args, offset=x.current.offset, tspan=x.t_span)
    similarities = similarity_outer(x, code_currents)
    
    return similarities, state
end


"""
    PhasorFixed <: Lux.AbstractLuxLayer

A dense layer with non-trainable (fixed) weights for phase-valued and spiking networks.
Weights and bias are stored in state, dynamics parameters in params.

# Fields
- `in_dims::Int`, `out_dims::Int`: Layer dimensions
- `activation::Function`: Normalization function
- `use_bias::Bool`: Whether to apply complex bias
- `init_weight`: Weight initializer or `nothing` for glorot_uniform
- `init_bias::Function`: Bias initializer
- `init_mode::Symbol`: Dynamics init (`:default` or `:hippo`)
- `return_type::SolutionType`: Output format for spiking inputs

# Parameters
- `log_neg_lambda` — per-channel decay (always trainable)

# State
- `weight` — fixed weight matrix
- `bias_real`, `bias_imag` — bias (when `use_bias=true`)

`ω` and `T` are derived on demand from `spk_args.t_period` via
[`period_to_angfreq`](@ref); shared across all channels (the shared-ω
ideal, see [`PhasorDense`](@ref)).
"""
struct PhasorFixed <: Lux.AbstractLuxLayer
    in_dims::Int
    out_dims::Int
    activation::Function
    use_bias::Bool
    init_weight
    init_bias::Function
    init_mode::Symbol
    return_type::SolutionType
    spk_args::SpikingArgs
end

function PhasorFixed(shape::Pair{<:Integer,<:Integer}, activation = normalize_to_unit_circle;
                     return_type::SolutionType = SolutionType(:spiking),
                     init_bias = default_bias,
                     use_bias::Bool = false,
                     init_weight = nothing,
                     init_mode::Symbol = :default,
                     spk_args::SpikingArgs = SpikingArgs(),
                     kwargs...)
    init_mode in (:default, :hippo) ||
        throw(ArgumentError("init_mode must be :default or :hippo (got :$init_mode). " *
                            "The :uniform mode was removed because it spread ω across " *
                            "channels; the ideal layers share one ω, and device frequency " *
                            "spread is modelled separately (docs/devices.md)."))
    return PhasorFixed(shape[1], shape[2],
                       activation,
                       use_bias,
                       init_weight,
                       init_bias,
                       init_mode,
                       return_type,
                       spk_args)
end

function _init_dynamics(l::PhasorFixed)
    if l.init_mode == :hippo
        λ_init, _ = hippo_legs_diagonal(l.out_dims)
        return log.(-λ_init)
    else  # :default
        return fill(Float32(log(0.2)), l.out_dims)
    end
end

function Lux.initialparameters(rng::AbstractRNG, l::PhasorFixed)
    return (log_neg_lambda = _init_dynamics(l),)
end

function Lux.initialstates(rng::AbstractRNG, l::PhasorFixed)
    # Weight in state (non-trainable)
    if l.init_weight !== nothing
        W = l.init_weight(rng, l.in_dims, l.out_dims)
    else
        W = glorot_uniform(rng, l.out_dims, l.in_dims)
    end
    state = (weight = W,)

    # Bias in state (non-trainable)
    if l.use_bias
        bias = l.init_bias(rng, (l.out_dims,))
        state = merge(state, (bias_real = Float32.(real.(bias)),
                               bias_imag = Float32.(imag.(bias))))
    end

    return state
end

_get_omega(l::PhasorFixed) = period_to_angfreq(l.spk_args.t_period)

# ---- Complex dispatch (weights from state) ----

function (a::PhasorFixed)(x::AbstractArray{<:Complex}, params::LuxParams, state::NamedTuple)
    y_real = state.weight * real.(x)
    y_imag = state.weight * imag.(x)
    y = y_real .+ 1.0f0im .* y_imag

    if a.use_bias
        bias_val = state.bias_real .+ 1.0f0im .* state.bias_imag
        y = y .+ bias_val
    end

    return y, state
end

# ---- Phase dispatch ----

function (a::PhasorFixed)(x::AbstractArray{<:Phase}, params::LuxParams, state::NamedTuple)
    xz = angle_to_complex(x)
    y, st_new = a(xz, params, state)
    y_normalized = a.activation(y)
    y_phase = complex_to_angle(y_normalized)
    return y_phase, st_new
end

# ---- Spiking dispatch ----

function (a::PhasorFixed)(x::SpikingCall, params::LuxParams, state::NamedTuple)
    current_call = CurrentCall(x)
    return a(current_call, params, state)
end

function (a::PhasorFixed)(x::CurrentCall, params::LuxParams, state::NamedTuple)
    # Split of concerns:
    #   a.spk_args  — dynamics (ω) for `k = λ + iω`.
    #   x.spk_args  — simulation-time concerns (solver, bias_current,
    #                 unrotate_solution, solution_to_train).
    spk_args = x.spk_args
    tspan = x.t_span

    # Compute output shape
    sample_I = x.current.current_fn(Float32(tspan[1]))
    out_shape = ndims(sample_I) >= 2 ? (a.out_dims, size(sample_I)[2:end]...) : (a.out_dims,)
    u0 = similar(sample_I, ComplexF32, out_shape)
    ignore_derivatives() do
        u0 .= zero(ComplexF32)
    end

    # Weight from state, dynamics from params
    W = state.weight
    ω_val = _get_omega(a)
    use_bias = a.use_bias && haskey(state, :bias_real)

    function dzdt(u, p, t)
        λ = -exp.(p.log_neg_lambda)
        k = ComplexF32.(λ .+ im .* ω_val)
        I_transformed = W * x.current.current_fn(t)
        result = k .* u .+ I_transformed
        if use_bias
            bias_val = state.bias_real .+ 1im .* state.bias_imag
            result = result .+ bias_current(bias_val, t, x.current.offset, spk_args)
        end
        return result
    end

    sol = spiking_solve(dzdt, u0, tspan, spk_args; p = params)

    if a.return_type.type == :phase
        u = unrotate_solution(sol.u, sol.t, spk_args=spk_args, offset=x.current.offset)
        y = a.activation.(u)
        phase = complex_to_angle.(y)
        return phase, state
    elseif a.return_type.type == :potential
        return sol, state
    elseif a.return_type.type == :current
        i_fn = t -> potential_to_current(sol(t), spk_args=spk_args)
        next_call = CurrentCall(LocalCurrent(i_fn, x.current.shape, x.current.offset + spiking_offset(spk_args)),
                                spk_args,
                                tspan)
        return next_call, state
    else #spiking
        train = solution_to_train(sol, tspan, spk_args=spk_args, offset=x.current.offset)
        next_call = SpikingCall(train, spk_args, tspan)
        return next_call, state
    end
end

###
### PhasorBind Layer (Fixed-Key Binding for EP)
###

"""
    PhasorBind(in_dims, key; use_bias=true, init_bias=zero_bias)

Fixed-key binding layer for EP. Applies element-wise phase binding:
    z_out = k ⊙ z_in  (complex multiplication: phase addition)

This is a unitary diagonal operator with energy term:
    Φ_bind = Re⟨diag(k) z_in, z_out⟩

Feedback is conj(k) ⊙ z_out, structurally identical to PhasorDense with W = diag(k).

# Arguments
- `in_dims::Int`: Input/output dimensionality (binding preserves dimension)
- `key::AbstractVector{<:Real}`: Phase key in [-1, 1] (units of π), length `in_dims`
- `use_bias::Bool`: Whether to add a learnable complex bias (default: true)
- `init_bias`: Bias initializer (default: `zero_bias`)
- `spk_args::SpikingArgs`: Spiking arguments for ODE/Spiking paths

# Example
```julia
key = rand(Float32, 64) .* 2 .- 1  # random phase key
layer = PhasorBind(64, key, use_bias=true)
```
"""
struct PhasorBind <: Lux.AbstractLuxLayer
    in_dims::Int
    out_dims::Int
    use_bias::Bool
    init_bias::Function
    key::Vector{Float32}  # phase key in [-1, 1] (units of π)
    spk_args::SpikingArgs
end

function PhasorBind(in_dims::Int, key::AbstractVector{<:Real};
                    use_bias::Bool = true,
                    init_bias = zero_bias,
                    spk_args::SpikingArgs = SpikingArgs())
    @assert length(key) == in_dims "Key length $(length(key)) must match in_dims $in_dims"
    out_dims = in_dims  # binding preserves dimensionality
    k = Float32.(key)
    return PhasorBind(in_dims, out_dims, use_bias, init_bias, k, spk_args)
end

# Also accept Phase key
function PhasorBind(in_dims::Int, key::AbstractVector{<:Phase};
                    use_bias::Bool = true,
                    init_bias = zero_bias,
                    spk_args::SpikingArgs = SpikingArgs())
    k = Float32.(Float32.(key))
    return PhasorBind(in_dims, out_dims, use_bias, init_bias, k, spk_args)
end

# Lux interface
function Lux.initialparameters(rng::AbstractRNG, l::PhasorBind)
    parameters = (key = l.key,)
    if l.use_bias
        bias = l.init_bias(rng, (l.out_dims,))
        parameters = merge(parameters, (
            bias_real = Float32.(real.(bias)),
            bias_imag = Float32.(imag.(bias))
        ))
    end
    return parameters
end

Lux.initialstates(::AbstractRNG, ::PhasorBind) = NamedTuple()

# ---- 2D Complex dispatch: z_out = diag(k) * z_in + bias ----
function (l::PhasorBind)(x::AbstractArray{<:Complex}, params::LuxParams, state::NamedTuple)
    k = params.key
    y = k .* x
    if l.use_bias
        bias_val = params.bias_real .+ 1.0f0im .* params.bias_imag
        y = y .+ bias_val
    end
    return y, state
end

# ---- 2D Phase dispatch ----
function (l::PhasorBind)(x::AbstractArray{<:Phase}, params::LuxParams, state::NamedTuple)
    xz = angle_to_complex(x)
    y, st = l(xz, params, state)
    y_phase = complex_to_angle(y)
    return y_phase, st
end

# ---- 3D Phase dispatch: direct phase addition per time step ----
function (l::PhasorBind)(x::AbstractArray{<:Phase, 3}, params::LuxParams, state::NamedTuple)
    # x: (C, L, B) - channels × time × batch
    k = params.key  # (C,)
    # Bind at each time step: z_out(t) = k ⊙ z_in(t)
    y = k .* x
    if l.use_bias
        bias_val = params.bias_real .+ 1.0f0im .* params.bias_imag
        y = y .+ reshape(bias_val, :, 1, 1)
    end
    # Return in phase domain
    y_phase = complex_to_angle(y)
    return y_phase, state
end

# SpikingCall / CurrentCall - delegate to complex path
function (l::PhasorBind)(x::SpikingCall, params::LuxParams, state::NamedTuple)
    return l(x.train, params, state)
end

function (l::PhasorBind)(x::CurrentCall, params::LuxParams, state::NamedTuple)
    # For CurrentCall, convert to complex and process
    # This is a simplified path - in practice would need proper ODE integration
    return l(x.train, params, state)
end

###
### Random Projection Layer
###

struct RandomProjection <: Lux.AbstractLuxLayer
    dim::Int # The dimension being projected, typically the feature dimension
end

function Lux.initialparameters(rng::AbstractRNG, layer::RandomProjection)
    return NamedTuple() # No trainable parameters
end

function Lux.initialstates(rng::AbstractRNG, layer::RandomProjection)
    # Create a random projection matrix W of size (dim, dim).
    # This matrix will project a vector of length `dim` to another vector of length `dim`.
    # Stored in state as it's non-trainable.
    projection_weights = randn(rng, Float32, layer.dim, layer.dim)
    return (weights = projection_weights, rng = Lux.replicate(rng))
end

# Call
function (rp::RandomProjection)(x::AbstractArray, params::LuxParams, state::NamedTuple)
    # x is expected to have its first dimension match rp.dim
    # e.g., x can be (dim, batch_size) or (dim, H, W, batch_size)
    
    current_size = size(x)
    if current_size[1] != rp.dim
        error("Input first dimension $(current_size[1]) must match layer dimension $(rp.dim)")
    end

    local y::AbstractArray
    if ndims(x) == 1 # Input is a vector (dim,)
        y = state.weights * x
    else # Input is a batched tensor (dim, other_dims...)
        x_reshaped = reshape(x, rp.dim, :)
        y_reshaped = state.weights * x_reshaped
        y = reshape(y_reshaped, current_size)
    end
    
    return y, state # State is not modified in the forward pass for this layer
end

struct RandomPhaseProjection <: LuxCore.AbstractLuxLayer
    dims
end

function RandomPhaseProjection(dims::Tuple{Vararg{Int}})
    return RandomPhaseProjection(dims)
end

function Lux.initialparameters(rng::AbstractRNG, layer::RandomPhaseProjection)
    return NamedTuple() # No trainable parameters
end

function Lux.initialstates(rng::AbstractRNG, layer::RandomPhaseProjection)
    # Create a random projection matrix W of size (dim, dim).
    # This matrix will project a vector of length `dim` to another vector of length `dim`.
    # Stored in state as it's non-trainable.
    projection_weights = rand(rng, (-1.0f0, 1.0f0), layer.dims)
    return (weights = projection_weights, rng = Lux.replicate(rng))
end

function (p::RandomPhaseProjection)(x::AbstractArray, params::LuxParams, state::NamedTuple)
    y = batched_mul(x, state.weights)
    return y, state
end

"""
Residual blocks
"""

"""
    ResidualBlock(dimensions, activation = normalize_to_unit_circle;
                  gate = :none, alpha0 = 0.1f0, branch_init_scale = 0.1f0, kwargs...)

Residual block for phase networks: `y = v_bind(x, g · ff(x))`, a phase-domain skip
connection (`v_bind(x, z) = remap_phase(x + z)` — addition in the phase domain,
whose identity element is `ff(x) = 0`).

# Identity-at-init (why the defaults matter)

To train deep stacks the branch must start *≈ identity*, i.e. emit output phase
≈ 0 at initialization. Otherwise each block applies a real phase rotation, those
rotations compound across depth into a random walk, and the representation
scrambles (the network collapses past a depth ceiling). The block ships with two
mechanisms that enforce identity-at-init:

- **Down-scaled branch init (default).** The branch `PhasorDense` weights are
  initialized with `branch_init_scale · glorot_uniform` (default γ = 0.1), so
  `ff(x) ≈ 0` at init and the block ≈ identity. Robust default — depth-robust
  with no extra parameters. Override with your own `init_weight`.
- **ReZero gate (`gate = :rezero`).** Adds a learnable scalar `α` per block
  (initialized to `alpha0`, default 0.1): `y = v_bind(x, α · ff(x))`. `α` lets the
  optimizer set each block's contribution (it typically shrinks with depth —
  adaptive depth allocation). Best for very deep stacks (≳30 layers). It benefits
  from a higher learning rate on `α` (e.g. ~5×) and adequate training epochs to
  warm up; with too small a budget it can underperform the plain down-scaled init.
- **Bundle gate (`gate = :bundle`).** Adds a learnable scalar `J` per block
  (parameter `alpha`, initialized to `alpha0`): `y = v_bind(x, ∠(1 + J·e^{iπ·ff(x)}))`,
  i.e. the output is the *superposition* of the skip (weight 1) and the bound
  branch (weight J), `normalize(x + J·v_bind(x, ff(x)))` in the complex domain.
  To first order in J it is the ReZero gate (`∠(1 + J e^{iθ}) ≈ J sin θ`), it is
  exactly identity at init for any J when `ff(x) ≈ 0`, and it is the gate to use
  with **equilibrium propagation**: its block energy is multilinear in the
  states, so the EP gradient is exact (see `src/ep.jl`, ResidualBlock section).
  Its spiking counterpart is [`spike_phase_bundle`](@ref).

Bias is on by default (the dominant conditioner for phase layers) — keep it on for
residual use.

# Fields
- `ff`: feed-forward `Chain` of `PhasorDense` layers
- `gate`: `:none` (plain bind), `:rezero` (learnable α gate) or `:bundle` (learnable
  superposition gate J, stored in the `alpha` parameter)
- `alpha0`: gate initialization (used when `gate` is `:rezero` or `:bundle`)
- `out_dims`: Output dimension of the block

See also: [`v_bind`](@ref) for the phase binding operation.
"""
struct ResidualBlock{F} <: Lux.AbstractLuxLayer
    ff::F
    gate::Symbol
    alpha0::Float32
    out_dims::Int
end

function ResidualBlock(dimensions::Tuple{Vararg{Int}},
                       activation = normalize_to_unit_circle;
                       gate::Symbol = :none,
                       alpha0::Real = 0.1f0,
                       branch_init_scale::Real = 0.1f0,
                       init_weight = nothing,
                       kwargs...)
    @assert length(dimensions) >= 2 "Must have at least 1 layer"
    gate in (:none, :rezero, :bundle) ||
        throw(ArgumentError("gate must be :none, :rezero or :bundle, got :$gate"))
    # Start the branch ≈ identity by down-scaling its weight init, unless the
    # caller supplies their own init_weight.
    iw = init_weight === nothing ?
        ((rng, dims...) -> Float32(branch_init_scale) .* glorot_uniform(rng, dims...)) :
        init_weight
    pairs = [dimensions[i] => dimensions[i+1] for i in 1:length(dimensions) - 1]
    layers = [PhasorDense(pair, activation; init_weight = iw, kwargs...) for pair in pairs]
    ff = Chain(layers...)
    out_dim = dimensions[end]
    return ResidualBlock(ff, gate, Float32(alpha0), out_dim)
end

function Lux.initialparameters(rng::AbstractRNG, rb::ResidualBlock)
    ps = (ff = Lux.initialparameters(rng, rb.ff),)
    return rb.gate in (:rezero, :bundle) ? merge(ps, (alpha = Float32[rb.alpha0],)) : ps
end

# Phase (units of π) of the superposition `1 + J·e^{iπφ}`: the bundle gate's
# branch contribution. Broadcasts over any Phase array; `alpha` is the (1,)
# gate parameter so it stays on-device.
_bundle_gate_phase(φ, alpha) = complex_to_angle(1f0 .+ alpha .* angle_to_complex(φ))
Lux.initialstates(rng::AbstractRNG, rb::ResidualBlock) = (ff = Lux.initialstates(rng, rb.ff),)

function (rb::ResidualBlock)(x, ps, st)
    # branch path
    ff_out, st_ff = rb.ff(x, ps.ff, st.ff)
    # phase-domain skip; ReZero gate scales the branch phase (α=0 ⇒ exact
    # identity); the bundle gate superposes skip and bound branch (J=0 ⇒ identity)
    y = if rb.gate === :rezero
        v_bind(x, ps.alpha .* ff_out)
    elseif rb.gate === :bundle
        v_bind(x, _bundle_gate_phase(ff_out, ps.alpha))
    else
        v_bind(x, ff_out)
    end
    return y, (ff = st_ff,)
end

"""
Phasor QKV Attention
"""


function score_scale(scores::AbstractArray{<:Real,3}; scale::AbstractVector)
    # `scale` is annotated without a `{<:Real}` parameter on purpose: an inline UnionAll on a
    # keyword is rebuilt on every call, and Zygote then compiles a new pullback per call (X13).
    #this function takes interference scores on [-1,1] of shape (Lq, Lk, B)
    # and exponentially scales them, normalising by the number of keys Lk
    d_k = size(scores,2)
    return exp.(scale .* scores) ./ d_k
end

function score_scale(potential::AbstractArray{<:Complex,3}, scores::AbstractArray{<:Real,3}; scale::AbstractVector)
    #this function takes an array of oscillator potentials on the complex domain
    # and multiplies them by using the real-valued interference scores transformed by the scaled exponential
    @assert size(potential, 3) == size(scores,3) "Batch dimensions of inputs must match"

    scores = permutedims(scores, (2,1,3))
    d_k = size(scores,1)
    scores = exp.(scale .* scores) ./ d_k
    scaled = batched_mul(potential, scores)
    return scaled
end

"""
    attend(q, k, v; scale=[1f0]) -> (output, scores)

Phase-domain attention. `q :: (D, Lq, B)`, `k :: (D, Lk, B)` and
`v :: (D, Lk, B)` are `Phase` arrays; `Lq` and `Lk` may differ
(cross-attention). With `s[i,j,b]` the cosine similarity of query `i`
and key `j`,

    scores[i,j,b] = exp(scale · s[i,j,b]) / Lk          (Lq, Lk, B)
    output[:,i,b] = angle( Σ_j v[:,j,b] · scores[i,j,b] )   (D, Lq, B)

i.e. values are summed in the complex domain, weighted by the scores of
the query they are read for. Returns the output and the `scores` array.
"""
function attend(q::AbstractArray{<:Phase, 3}, k::AbstractArray{<:Phase, 3}, v::AbstractArray{<:Phase, 3}; scale::AbstractArray=[1.0f0,])
    @assert size(k, 2) == size(v, 2) "attend: keys and values must have the same length; got k=$(size(k)), v=$(size(v))"
    #compute qk scores
    #produces (qt kt b)
    scores = score_scale(similarity_outer(q, k, dims=2), scale=scale)
    #do complex-domain matrix multiply of values by scores
    v = angle_to_complex(v)
    #multiply each value by the scores across batch
    #(v kt b) * (kt qt b) ... (v kt) * (kt qt) over b; the scores are
    #(qt kt b), so they are transposed to (kt qt b) first
    output = batched_mul(v, permutedims(scores, (2, 1, 3)))
    output = complex_to_angle(output)
    return output, scores
end



"""
    attend(q::SpikingTypes, k::SpikingTypes, v::SpikingTypes; spk_args, tspan, return_solution=false, scale=[1.0f0]) -> Tuple

Compute attention between spiking neural representations using phase similarity.
Core attention mechanism for spiking transformer architectures.

# Arguments
- `q, k, v`: Query, key, and value spike trains
- `spk_args::SpikingArgs`: Spiking neuron parameters
- `tspan`: Time span for simulation
- `return_solution::Bool`: Whether to return raw potentials
- `scale::AbstractArray`: Attention scaling factor

# Implementation
1. Computes temporal similarity between query and key spikes
2. Converts value spikes to oscillator potentials
3. Scales and combines values based on similarities
4. Optionally converts back to spike train

Returns:
- Spike train or potentials representing attended values
- Attention scores over time

See also: [`attend`](@ref) for phase-based version
"""
function attend(q::SpikingTypes, k::SpikingTypes, v::SpikingTypes; spk_args::SpikingArgs, tspan::Tuple{<:Real, <:Real}=(0.0f0, 10.0f0), return_solution::Bool = false, scale::AbstractArray=[3.0f0,])
    #compute the similarity between the spike trains
    #produces [time][b qt kt]
    scores = similarity_outer(q, k, spk_args=spk_args, tspan=tspan)
    #convert the values to potentials
    values = oscillator_bank(v, tspan=tspan, spk_args=spk_args)
    #multiply by the scores found at each time step (score_scale transposes
    #the (qt kt b) scores and normalises by the number of keys)
    output_u = score_scale.(values.u, scores, scale=scale)
    if return_solution 
        return output_u 
    end

    output = solution_to_train(output_u, values.t, tspan, spk_args=spk_args, offset=v.offset)
    return output, scores
end

struct PhasorAttention <: Lux.AbstractLuxLayer
    init_scale::Real
end

function PhasorAttention()
    return PhasorAttention(3.0f0)
end

function Lux.initialparameters(rng::AbstractRNG, attention::PhasorAttention)
    params = (scale = [attention.init_scale,],)
end

function Lux.initialstates(rng::AbstractRNG, attention::PhasorAttention)
    return NamedTuple()
end

function (a::PhasorAttention)(q::AbstractArray{<:Phase,3}, k::AbstractArray{<:Phase,3}, v::AbstractArray{<:Phase,3}, ps::LuxParams, st::NamedTuple)
    result, scores = attend(q, k, v, scale=ps.scale)

    return result, (scores=scores,)
end

identity_layer = Chain(x -> x,)

"""
    SingleHeadAttention <: LuxCore.AbstractLuxContainerLayer{(:q_proj, :k_proj, :v_proj, :attention, :out_proj)}

Single-head attention mechanism for phase-based transformers.
Implements attention using phase similarity for key-query interactions.

# Fields
- `q_proj`: Query projection layer
- `k_proj`: Key projection layer
- `v_proj`: Value projection layer
- `attention`: Attention scoring mechanism
- `out_proj`: Output projection layer

# Implementation Details
1. Projects input to query/key/value representations
2. Computes attention scores using phase similarity
3. Combines values weighted by attention scores
4. Projects combined values to output space

Can operate on both direct phase inputs and spiking representations.
See also: [`attend`](@ref) for the core attention computation
"""
struct SingleHeadAttention <: LuxCore.AbstractLuxContainerLayer{(:q_proj, :k_proj, :v_proj, :attention, :out_proj)}
    q_proj
    k_proj
    v_proj
    attention
    out_proj
end

function SingleHeadAttention(d_input::Int, d_model::Int; init=variance_scaling, kwargs...)
    default_model = () -> Chain(ResidualBlock((d_input, d_model)))

    q_proj = get(kwargs, :q_proj, default_model())
    k_proj = get(kwargs, :k_proj, default_model())
    v_proj = get(kwargs, :v_proj, default_model())
    scale = get(kwargs, :scale, 1.0f0)
    attention = get(kwargs, :attention, PhasorAttention(scale))
    out_proj = get(kwargs, :out_proj, PhasorDense(d_model => d_input; init))
    

    SingleHeadAttention(
        q_proj,  # Query
        k_proj,  # Key
        v_proj,  # Value
        attention, # Attention mechanism
        out_proj,   # Output
    )
end

function (m::SingleHeadAttention)(q, kv, ps, st)
    q, _ = m.q_proj(q, ps.q_proj, st.q_proj)
    k, _ = m.k_proj(kv, ps.k_proj, st.k_proj)
    v, _ = m.v_proj(kv, ps.v_proj, st.v_proj)
    
    # Single-head attention (nheads=1)
    attn_out, scores = m.attention(q, k, v, ps.attention, st.attention)
    output = m.out_proj(attn_out, ps.out_proj, st.out_proj)[1]
    
    return output, (scores = scores,)
end

struct SingleHeadCABlock <: LuxCore.AbstractLuxContainerLayer{(:attn, :q_norm, :kv_norm, :ff_norm, :ff)}
    attn::SingleHeadAttention
    attn_mask::AbstractArray
    q_norm
    kv_norm
    ff_norm
    ff
end

function SingleHeadCABlock(d_input::Int, d_model::Int, n_q::Int, n_kv::Int; attn_mask=ones(Float32, n_q, n_kv), dropout::Real=0.1f0, kwargs...)
    SingleHeadCABlock(
        SingleHeadAttention(d_input, d_model; kwargs...),
        attn_mask,
        LayerNorm((d_model, n_q)),
        LayerNorm((d_model, n_kv)),
        LayerNorm((d_model, n_q)),
        Chain(PhasorDense(d_input => d_model),
            Dropout(dropout),
            PhasorDense(d_model => d_input)),
    )
end

function (tb::SingleHeadCABlock)(q, kv, ps, st)
    # Attention path
    #norm_q = tb.q_norm(q, ps.q_norm, st.q_norm)[1]
    #norm_kv = tb.kv_norm(kv, ps.kv_norm, st.kv_norm)[1]
    attn_out, st_attn = tb.attn(q, kv, ps.attn, st.attn)
    attn_masked = attn_out .* tb.attn_mask
    x = v_bind(q, attn_masked)
    
    # Feed-forward path
    #norm_x = tb.ff_norm(x, ps.ff_norm, st.ff_norm)[1]
    ff_out, st_ff = tb.ff(x, ps.ff, st.ff)
    x = v_bind(x, ff_out)
    
    return x, merge(st_attn, st_ff)
end

"""
    _adjust_ssm_lr!(opt_state, ps, lr_ssm)

Walk the optimizer state tree and set the learning rate for SSM dynamics parameters
(`log_neg_lambda`, `omega`) to `lr_ssm`, leaving all other parameters unchanged.
"""
function _adjust_ssm_lr!(opt_state, ps, lr_ssm)
    ssm_keys = (:log_neg_lambda, :omega)
    for (kp, _) in Optimisers.trainables(ps, path=true)
        if last(kp.keys) in ssm_keys
            node = opt_state
            for k in kp.keys
                node = getproperty(node, k)
            end
            Optimisers.adjust!(node, lr_ssm)
        end
    end
end

"""
    _adjust_alpha_lr!(opt_state, ps, lr_alpha)

Walk the optimizer state tree and set the learning rate for ReZero gate
parameters (`alpha`, from `ResidualBlock(gate=:rezero)`) to `lr_alpha`, leaving
all other parameters unchanged. The gate warms up from a small value, so it
typically benefits from a higher LR than the rest of the network (e.g. ~5×).
Supports integer indices in the parameter path (e.g. gates held in a `Vector`).
"""
function _adjust_alpha_lr!(opt_state, ps, lr_alpha)
    for (kp, _) in Optimisers.trainables(ps, path=true)
        if last(kp.keys) === :alpha
            node = opt_state
            for k in kp.keys
                node = k isa Integer ? node[k] : getproperty(node, k)
            end
            Optimisers.adjust!(node, lr_alpha)
        end
    end
end

"""
    _apply_weight_decay(gs, ps, wd)

Add L2 weight decay to gradients for `:weight` parameters only.
Returns a modified gradient tree. SSM dynamics parameters (log_neg_lambda, omega)
and bias parameters are not penalized.
"""
function _apply_weight_decay(gs, ps, wd)
    decay_keys = (:weight,)
    for (kp, param) in Optimisers.trainables(ps, path=true)
        if last(kp.keys) in decay_keys
            # Navigate to the corresponding gradient leaf
            g_node = gs
            for k in kp.keys[1:end-1]
                g_node = getproperty(g_node, k)
            end
            old_g = getproperty(g_node, last(kp.keys))
            # gs is a NamedTuple tree — we can't mutate it, so we accumulate
            # the decay into the gradient via broadcasting (creates new array)
            new_g = old_g .+ eltype(old_g)(wd) .* param
            # Rebuild the leaf. Since NamedTuples are immutable, we use
            # Optimisers.trainables to identify locations but apply decay
            # in-place on the gradient array (which IS mutable).
            old_g .= new_g
        end
    end
    return gs
end

"""
    train(model, ps, st, train_loader, loss, args; optimiser=Optimisers.Adam, verbose=false, sample_gradients=0, early_stop=false, early_stop_window=5)

Train a phase-based neural network using gradient descent.

# Arguments
- `model`: Network model (any Lux.jl compatible architecture)
- `ps`: Model parameters
- `st`: Model state
- `train_loader`: Data loader providing (x, y) batches
- `loss`: Loss function(x, y, model, params, state)
- `args::Args`: Training configuration
- `optimiser`: Optimization algorithm (default: Adam)
- `verbose::Bool`: Whether to print loss values
- `sample_gradients::Int`: Frequency of gradient sampling (0 to disable)
- `early_stop::Bool`: Stop training if the mean loss over the last `early_stop_window`
  batches exceeds the mean over the preceding `early_stop_window` batches (default: false)
- `early_stop_window::Int`: Number of batches in each comparison window (default: 5).
  Requires at least `2 * early_stop_window` completed batches before checking.

# Returns
- `losses`: Array of loss values during training
- `ps`: Updated parameters
- `st`: Updated state
- `gradients`: Sampled gradients (only when `sample_gradients > 0`)

Automatically handles CPU/GPU device placement based on args.backend.

# Training features
- **Differential LR**: Set `args.lr_ssm` to use a lower learning rate for SSM dynamics
  parameters (`log_neg_lambda`, `omega`) vs connection weights. Set `args.lr_alpha`
  to use a separate (typically higher, e.g. ~5×) learning rate for `ResidualBlock`
  ReZero gate parameters (`alpha`), which warm up from a small value.
- **Weight decay**: Set `args.weight_decay > 0` to apply L2 regularization to weight
  matrices only (not SSM dynamics parameters).
- **Cosine schedule**: Set `args.cosine_schedule = true` to anneal learning rates from
  initial values down to `args.lr_min` over training.
- **GC interval**: Set `args.gc_interval > 0` to reduce garbage collection frequency
  (useful for SSM convolution workloads that don't accumulate ODE solution objects).
"""
function train(model, ps, st, train_loader, loss, args;
               optimiser = Optimisers.Adam,
               verbose::Bool = false,
               sample_gradients::Int = 0,
               early_stop::Bool = false,
               early_stop_window::Int = 5)
   device = select_device(args.backend)
   @info "Training on $(args.backend)"

   ## Optimizer
   opt_state = Optimisers.setup(optimiser(args.lr), ps)

   # Differential learning rates for SSM dynamics parameters
   use_ssm_lr = args.lr_ssm > 0 && args.lr_ssm != args.lr
   if use_ssm_lr
       _adjust_ssm_lr!(opt_state, ps, args.lr_ssm)
   end

   # Differential learning rate for ReZero gate parameters (`alpha`)
   use_alpha_lr = args.lr_alpha > 0 && args.lr_alpha != args.lr
   if use_alpha_lr
       _adjust_alpha_lr!(opt_state, ps, args.lr_alpha)
   end

   # Precompute total steps for cosine schedule
   use_cosine = args.cosine_schedule
   total_steps = args.epochs * length(train_loader)

   # GC interval
   gc_every = args.gc_interval > 0 ? args.gc_interval : 1

   losses = []
   gradients = []
   step_count = 0
   stopped_early = false

   ## Training
   for epoch in 1:args.epochs
       for (x, y) in train_loader
           step_count += 1
           x = x |> device
           y = y |> device

           lf = p -> loss(x, y, model, p, st)
           lossval, gs = withgradient(lf, ps)
           if verbose
               println(reduce(*, ["Epoch ", string(epoch), " loss: ", string(lossval)]))
           end
           append!(losses, lossval)

           # Save gradients if sampling is enabled and we're at a sampling step
           if sample_gradients > 0 && (step_count % sample_gradients == 0)
               push!(gradients, deepcopy(gs[1]))
           end

           # Apply weight decay to gradient (weights only, not SSM params)
           if args.weight_decay > 0
               _apply_weight_decay(gs[1], ps, args.weight_decay)
           end

           opt_state, ps = Optimisers.update(opt_state, ps, gs[1]) ## update parameters

           # Cosine LR schedule: anneal from initial LR to lr_min
           if use_cosine
               progress = step_count / total_steps
               cos_mult = 0.5 * (1.0 + cos(Float64(pi) * progress))
               lr_t = args.lr_min + (args.lr - args.lr_min) * cos_mult
               Optimisers.adjust!(opt_state, lr_t)
               if use_ssm_lr
                   lr_ssm_t = args.lr_min + (args.lr_ssm - args.lr_min) * cos_mult
                   _adjust_ssm_lr!(opt_state, ps, lr_ssm_t)
               end
               if use_alpha_lr
                   lr_alpha_t = args.lr_min + (args.lr_alpha - args.lr_min) * cos_mult
                   _adjust_alpha_lr!(opt_state, ps, lr_alpha_t)
               end
           end

           # Early stopping: compare mean of last window vs preceding window
           if early_stop && length(losses) >= 2 * early_stop_window
               w = early_stop_window
               current_avg = sum(losses[end-w+1:end]) / w
               prev_avg    = sum(losses[end-2w+1:end-w]) / w
               if current_avg > prev_avg
                   verbose && @info "Early stopping at step $step_count: mean loss increased from $(round(prev_avg, digits=6)) to $(round(current_avg, digits=6))"
                   stopped_early = true
                   break
               end
           end

           # Prompt Julia's GC to reclaim Zygote tape and ODE solution objects from
           # this step before the next forward/backward solve begins.  Without this,
           # large sol.u arrays (one per saveat point) accumulate on the host and GPU.
           if step_count % gc_every == 0
               GC.gc(false)
               reclaim_device!(device)
           end
       end
       stopped_early && break
   end

   if sample_gradients > 0
       return losses, ps, st, gradients
   else
       return losses, ps, st
   end
end


"""
Other utilities
"""

struct MinPool <: LuxCore.AbstractLuxWrapperLayer{:pool}
    pool
end

function MinPool()
    # Default constructor creates a MaxPool with default parameters
    return MinPool(MaxPool())
end

# Additional constructors to allow specifying the pooling size directly.
# Accept a tuple of dimensions (e.g., (2, 2)) and construct the underlying
# MaxPool layer accordingly.
function MinPool(pool_size::Tuple{Vararg{Int}})
    return MinPool(MaxPool(pool_size))
end

# Allow constructing from an existing MaxPool instance.
# This is the inner constructor which will be called automatically
# function MinPool(pool::MaxPool)
#     # The default struct constructor will be used
# end

function (mp::MinPool)(x, ps, st)
    # Apply the underlying MaxPool (stored in `mp.pool`) to the negated input,
    # then negate the result to achieve min‑pooling behavior.
    y, st_new = mp.pool(-1.0f0 .* x, ps, st)
    return -1.0f0 .* y, st_new
end

"""
    (m::Union{MaxPool, MinPool})(x::SpikingCall, ps::LuxParams, st::NamedTuple)

Extend MaxPool to handle SpikeTrain inputs by selecting the spike with maximum
decoded phase value over the pooling dimensions.

# Arguments
- `x::SpikingCall`: Input spiking call
- `ps::LuxParams`: Layer parameters
- `st::NamedTuple`: Layer state

# Operation
1. Converts each spike to its corresponding phase value using `train_to_phase`
2. Finds the maximum phase value over the pooling dimensions
3. Returns a new SpikeTrain with the selected spike(s), preserving temporal offset

# Returns
- `output_train::SpikeTrain`: Spike train containing only maximum phase spikes
- `st::NamedTuple`: Unchanged state
"""
function (pool::Union{MaxPool, MinPool})(call::SpikingCall, params::LuxParams, state::NamedTuple)
    call.train.charges === nothing ||
        throw(ArgumentError("spiking Max/MinPool selects spikes by phase only and would drop per-spike charges (Hill emission); not supported"))
    if on_gpu(call.train)
        #move to CPU if necessary
        gpu = true
        dev = get_device(call.train.times)
        train = SpikeTrain(call.train)
    else
        gpu = false
        train = call.train
    end

    #calculate the phase values represented by each spike in each resonant period
    phases = train_to_phase(train, spk_args=call.spk_args)
    max_phases = map(x -> pool(x, params, state)[1],
                    eachslice(phases, dims=ndims(phases)))
    #convert those extremum phase values back to spikes
    trains = map(x -> phase_to_train(x, 
                                    spk_args=call.spk_args,
                                    repeats=1,
                                    offset=call.train.offset),
                                    max_phases)
    #look up what the offset for that spiking cycle is & adjust the spikes to match
    n_slices = size(phases, ndims(phases))
    cycles = generate_cycles(call.t_span, call.spk_args, call.train.offset)[1:n_slices]
    trains = map(x -> delay_train(x[1], call.spk_args.t_period * x[2], 0.0f0),
                        zip(trains, cycles))
    #concatenate each train together for a single pooled output
    new_train = vcat_trains(trains...)

    if gpu
        new_train = SpikeTrainGPU(new_train; device=dev)
    end
    new_call = SpikingCall(new_train, call.spk_args, call.t_span)
    return new_call, state
end

"""
    TrackOutput{L<:Lux.AbstractLuxLayer} <: Lux.AbstractLuxLayer

Wrapper layer that records intermediate outputs during forward passes.
Useful for analyzing internal representations in phase networks.

# Fields
- `layer::L`: The layer whose outputs to track

# State
Maintains a tuple of all intermediate outputs in the state.outputs field.
Each forward pass appends its output to this tuple.

# Usage
```julia
tracked_layer = TrackOutput(PhasorDense(64 => 32))
y, st = tracked_layer(x, ps, st)
intermediate_outputs = st.outputs  # Access all recorded outputs
```

Useful for visualization, analysis, and debugging of phase networks.
"""
struct TrackOutput{L<:Lux.AbstractLuxLayer} <: Lux.AbstractLuxLayer
    layer::L
end

# Forward parameter initialization to inner layer
Lux.initialparameters(rng::AbstractRNG, t::TrackOutput) = 
    (layer=Lux.initialparameters(rng, t.layer),)

# Forward state initialization and add output tracking
function Lux.initialstates(rng::AbstractRNG, t::TrackOutput)
    st_layer = Lux.initialstates(rng, t.layer)
    return merge(st_layer, (outputs=(),))
end

function (t::TrackOutput)(x, ps, st)
    y, st_layer = Lux.apply(t.layer, x, ps.layer, st)
    new_st = merge(st_layer, (outputs=(st.outputs..., y),))
    return y, new_st
end

"""
    variance_scaling(rng::AbstractRNG, shape::Integer...; mode="avg", scale=0.66f0)

Initialize network weights using variance scaling initialization.
Adapts the scale based on input/output dimensions to maintain stable variances.

# Arguments
- `rng::AbstractRNG`: Random number generator
- `shape::Integer...`: Dimensions of weight matrix/tensor
- `mode::String`: Scaling mode ("fan_in", "fan_out", or "avg")
- `scale::Real`: Base scaling factor (default: 0.66f0)

# Modes
- "fan_in": Scale based on input dimension
- "fan_out": Scale based on output dimension
- "avg": Scale based on average of input/output dimensions

Returns weights initialized from truncated normal distribution with
computed standard deviation.
"""
function variance_scaling(rng::AbstractRNG, shape::Integer...; mode::String = "avg", scale::Real = 0.66f0)
    fan_in = shape[end]
    fan_out = shape[1]

    if mode == "fan_in"
        scale /= max(1.0f0, fan_in)
    elseif mode == "fan_out"
        scale /= max(1.0f0, fan_out)
    else
        scale /= max(1.0f0, (fan_in + fan_out) / 2.0f0)
    end

    stddev = sqrt(scale) / 0.87962566103423978f0
    return truncated_normal(rng, shape..., mean = 0.0f0, std = stddev)
end

function square_variance(rng::AbstractRNG, shape::Integer; kwargs...)
    weights = variance_scaling(rng, shape, shape; kwargs...)
    weights[diagind(weights)] .= 1.0f0
    return weights
end