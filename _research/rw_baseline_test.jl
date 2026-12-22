#========================================================
SCRIPT TO FIT A RW BETA TO THE ODE
=========================================================#  

using DrWatson
@quickactivate("UDE_FUNCTIONAL_FORMS")
using ComponentArrays
using DataFrames
using DifferentialEquations
using Plots
using JLD2
using SciMLSensitivity
using Random
using Turing
using Distributions
using LinearAlgebra
using StatsBase
using Zygote          # reverse-mode AD for NUTS (gradients of the ODE via an adjoint)

# Call module
using UDE_FUNCTIONAL_FORMS

# functions to copy elsewhere

# p = vector of daily β values
function make_seird_rw(sigma, gamma, delta)
    function seird_rw!(du, u, p, t)          
        S, E, I, R, D = u
        N = S + E + I + R
        # Piecewise (e.g. beta is constant for a day)
        d = clamp(floor(Int, t), 1, length(p)) 
        β = p[d]
        du[1] = -β * S * I / N
        du[2] =  β * S * I / N - sigma * E
        du[3] =  sigma * E - (gamma + delta) * I
        du[4] =  gamma * I
        du[5] =  delta * I
    end
end

@model function rw_beta(y, prob, T, gamma, delta, scale, Σ, sigma_obs)
    R0   ~ Uniform(1.2, 6.0)
    xi    ~ truncated(Normal(0, 0.05); lower = 0)
    # Estimated σ_obs (collapsed towards 0 at noise 0 -> step size ~5e-4, tree depth 10):
    # sigma_obs ~ truncated(Normal(0, 0.1);  lower = 0)
    # Now fixed and passed in (a fraction of the training range)

    # --- Non-centred version (first tried; mixed badly at noise 0: step size ~5e-4, tree depth 10, R-hat > 2) ---
    # z    ~ filldist(Normal(0, 1), T - 1)
    # logbeta = log(R0 * (gamma + delta)) .+ xi .* vcat(0, cumsum(z))

    # --- Centred version: sample the log β path directly ---
    # Given log β₁ and ξ, the RW path on days 2:T is exactly MvNormal with covariance ξ²·min(i, j)
    lb1 = log(R0 * (gamma + delta))
    logbeta_rest ~ MvNormal(fill(lb1, T - 1), xi^2 .* Σ)
    logbeta = vcat(lb1, logbeta_rest)

    beta = exp.(logbeta)

    # Tried with autotsit5() for consistency with the UDE, but it was slow -> trying with Tsit5() now -> didn't solve it
    # ForwardDiff version (no adjoint; ~1.5 s per gradient at T = 365):
    # sol = solve(remake(prob; p = beta), Tsit5(); saveat = 1, tstops = 1:T, abstol = 1e-8, reltol = 1e-8)
    # Adjoint version for reverse-mode AD (~22 ms per gradient at T = 365; gradient matches ForwardDiff to ~6e-5).
    # If new divergences appear, try InterpolatingAdjoint(autojacvec = EnzymeVJP()) (more accurate, ~3x slower)
    sol = solve(remake(prob; p = beta), Tsit5(); saveat = 1, tstops = 1:T, abstol = 1e-8, reltol = 1e-8,
                sensealg = GaussAdjoint(autojacvec = EnzymeVJP()))
    if !SciMLBase.successful_retcode(sol) || length(sol.t) < T
        Turing.@addlogprob! -Inf
        return
    end
    I = Array(sol)[3, 1:T]

    # Gaussian on the NMSE scale (data divided by the range, as loss_nmse does)
    y ~ MvNormal(I[2:T] ./ scale, sigma_obs^2 * LinearAlgebra.I)
    return logbeta
end

#========================================================
DEFINE HYPERPARAMETERS
=========================================================#

const NOISE_LEVELS  = [0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4]
const TRAIN_LENGTHS = [7, 14, 21, 28, 35, 42, 49, 56, 60, 63, 70, 77, 84, 91, 100, 125, 150, 175, 200, 365]

# Solver to match the UDE
const BASELINE_SOLVER = AutoTsit5(Rosenbrock23())

const BASELINE_LOCATIONS = sort(collect(keys(POPULATION)))

# Diagnostic plots are secondary: if one fails to render (e.g. a GR layout error), print a
# warning and carry on, so the fit is still saved (results.jld2 is written after the plots)
function safe_savefig(p, path)
    try
        savefig(p, path)
    catch e
        println("WARNING: plot not saved ($(basename(path))): ", first(sprint(showerror, e), 200))
    end
end

sweep_combos = vcat(
    [(train_length=365, noise=n) for n in NOISE_LEVELS],
    [(train_length=tl, noise=0.0) for tl in TRAIN_LENGTHS if tl != 365],
)

#for (train_length, noise) in sweep_combos
    #========================================================
    DEFINE INITIAL STATE
    =========================================================#

    # Latent period of 3 days represented by incubation rate sigma
    sigma = 1/3 
    # Infectious period of 10 days represented by recovery rate gamma
    gamma = 1/10

    # Define initial state same as the generated data
    # Retrieve fixed parameters
    E0 = 1.0
    R0_recovered = 0.0
    D0 = 0.0

    #========================================================
    DEFINE MODEL SETTINGS (outside location loop to avoid scoping issues)
    =========================================================#

    adam_learning_rate = 1e-3

    maxiters_adam = 2500
    maxiters_lbfgs = 2000

    # just testing one location
    train_length = 63
    noise = 0.0
    location = "MA"
    beta_function = beta_exp

    # Define the timespan for the ODE solver (needs train_length, so after it is set)
    tspan = [1, train_length]


    #for location in BASELINE_LOCATIONS, beta_function = [beta_exp, beta_mixed, beta_rational]

        # No loop in the prototype, so stop with a clear message instead of `continue`
        @assert isfile(datadir("exp_pro", "synthetic_data", "synthetic_trajectories_HQ_$(beta_function)", "synthetic_$(location)", "noise=$(noise).jld2")) "Synthetic data file not found for $(location), $(beta_function), noise=$(noise)"

        model_name = "rw_baseline"

        sim_name = "rw_baseline_beta=$(beta_function)_traindata=$(train_length)_noise=$(noise)"
        println("Running simulation for location: $(location), beta=$(beta_function), train_length=$(train_length), noise=$(noise)")

        # Retrieve the result of the constant beta fit
        constant_sim_name = "constant_baseline_beta=$(beta_function)_traindata=$(train_length)_noise=$(noise)"
        base = JLD2.load(datadir("exp_pro","sims","constant_baseline", constant_sim_name, "synthetic_$(location)", "results.jld2"))
        beta0_hat = base["beta0_hat"]

        loc_foldername = "synthetic_$(location)"
        data_dir = datadir("exp_pro", "sims", model_name, sim_name, loc_foldername)
        # Skip check for the production loop; in the prototype just warn (`continue` needs a loop)
        if isfile(joinpath(data_dir, "results.jld2"))
            println("Note: results already exist for $(location) with noise=$(noise) and beta=$(beta_function); this run will not skip them.")
        end
        mkpath(data_dir)
        #========================================================
        LOAD DATA
        =========================================================#

        dataset = JLD2.load(datadir("exp_pro", "synthetic_data","synthetic_trajectories_HQ_$(beta_function)", "synthetic_$(location)", "noise=$(noise).jld2"))
        true_dataset = noise == 0 ? dataset : JLD2.load(datadir("exp_pro", "synthetic_data","synthetic_trajectories_HQ_$(beta_function)", "synthetic_$(location)", "noise=0.0.jld2"))

        data = dataset["infectious"]
        training_data = data[1:train_length]
        true_data = true_dataset["infectious"]
        days = dataset["days"]

        population = POPULATION[location]
        prevalence = PREVALENCE[location]
        delta = DELTA[location]
        R0_reproduction = R0_REPRODUCTION[location]
        zeta = ZETA[location]

        # Derive other parameters
        beta0 = R0_reproduction * (gamma + delta)
        I0 = max(1.0, prevalence * population)
        S0 = population - E0 - I0 - R0_recovered - D0

        # Define initial state
        u0 = [S0, E0, I0, R0_recovered, D0]

        # Number of training days and the NMSE normalisation (range of the training data)
        T = train_length
        scale = maximum(training_data) - minimum(training_data)

        # Placeholder daily β vector (the model replaces it with the sampled walk)
        p_init = fill(beta0, T)

        prob = ODEProblem(make_seird_rw(sigma, gamma, delta), u0, tspan, p_init)


        # prior predictive check
        y_scaled = training_data[2:T] ./ scale
        # RW covariance (unit step SD) for the centred version: Cov(Σᵢ, Σⱼ) = min(i, j)
        Σ = Float64[min(i, j) for i in 1:T-1, j in 1:T-1]
        # Fixed observation SD on the range-scaled data (noise 0: σ_obs not identifiable)
        sigma_obs = 0.01
        m = rw_beta(y_scaled, prob, T, gamma, delta, scale, Σ, sigma_obs)
        prior_chain = sample(m, Prior(), 200)
        

        R0_start = clamp(beta0_hat / (gamma + delta), 1.25, 5.95)
        # Non-centred starting values:
        # init = (R0 = R0_start, xi = 0.02, sigma_obs = 0.05, z = zeros(T - 1))
        # Centred starting values: flat log β path at the constant-β fit
        # Centred starting values with estimated σ_obs:
        # init = (R0 = R0_start, xi = 0.02, sigma_obs = 0.05, logbeta_rest = fill(log(beta0_hat), T - 1))
        init = (R0 = R0_start, xi = 0.02, logbeta_rest = fill(log(beta0_hat), T - 1))

        # Short test run (200 warm-up + 200 draws per chain) to check the step size has recovered
        # ForwardDiff version:
        # t = @elapsed chain = sample(m, NUTS(200, 0.65; adtype = AutoForwardDiff()),
        #                             MCMCThreads(), 200, 4; initial_params = fill(InitFromParams(init), 4))
        # Reverse-mode AD with Zygote (uses the adjoint set in rw_beta); AutoZygote isn't exported by Turing
        t = @elapsed chain = sample(m, NUTS(200, 0.65; adtype = Turing.ADTypes.AutoZygote()),
                                    MCMCThreads(), 200, 4; initial_params = fill(InitFromParams(init), 4))

        # Step-size and tree-depth check (healthy: step size ~0.01-0.5, tree depth < 10)
        println("mean tree depth per chain: ", vec(mean(chain[Turing.FlexiChains.Extra(:tree_depth)]; dims = 1)))
        println("step size per chain: ", vec(mean(chain[Turing.FlexiChains.Extra(:step_size)]; dims = 1)))

        # Save the chain first, so plots/diagnostics don't need a re-run
        JLD2.save(joinpath(data_dir, "chain.jld2"), "chain", chain, "run_time_s", t, "sigma_obs", sigma_obs)

        println("Run time (s): ", t)
        # Turing 0.49 returns a FlexiChains chain (not MCMCChains); summarystats comes from StatsBase
        display(StatsBase.summarystats(chain))                     
        # Sampler statistics are stored as "extras" in FlexiChains
        n_div = sum(skipmissing(vec(chain[Turing.FlexiChains.Extra(:numerical_error)])))
        println("Divergences: ", n_div) 

        #========================================================
        PLOTS: posterior β(t) and I(t) against the truth
        =========================================================#

        # Posterior draws, pooled over chains: each column is one draw
        R0_draws = vec(Array(chain[@varname(R0)]))
        lbr_draws = vec(Array(chain[@varname(logbeta_rest)]))         
        logbeta_draws = reduce(hcat, [vcat(log(R0_draws[k] * (gamma + delta)), lbr_draws[k])
                                      for k in eachindex(R0_draws)])  
        beta_draws = exp.(logbeta_draws)

        # Re-solve the ODE for each draw to get I(t) (same settings as in the model)
        I_draws = reduce(hcat, [Array(solve(remake(prob; p = beta_draws[:, k]), Tsit5();
                                            saveat = 1, tstops = 1:T, abstol = 1e-8, reltol = 1e-8))[3, 1:T]
                                for k in axes(beta_draws, 2)])         

        # Pointwise median and 50% / 95% intervals across draws
        qband(M, q) = [quantile(view(M, t, :), q) for t in axes(M, 1)]

        # True β(t): the β(I) function evaluated on the noise-free prevalence
        beta_true = beta_function(location, true_data[1:T])

        p_beta = plot(1:T, qband(beta_draws, 0.5); ribbon = (qband(beta_draws, 0.5) .- qband(beta_draws, 0.025),
                                                             qband(beta_draws, 0.975) .- qband(beta_draws, 0.5)),
                      fillalpha = 0.2, lw = 0, color = :steelblue, label = "95% CrI")
        plot!(p_beta, 1:T, qband(beta_draws, 0.5); ribbon = (qband(beta_draws, 0.5) .- qband(beta_draws, 0.25),
                                                             qband(beta_draws, 0.75) .- qband(beta_draws, 0.5)),
              fillalpha = 0.35, lw = 2, color = :steelblue, label = "RW median (50% CrI)")
        plot!(p_beta, 1:T, beta_true; lw = 2, ls = :dash, color = :black, label = "True β(t)")
        hline!(p_beta, [beta0_hat]; color = :grey, ls = :dot, label = "Constant-β fit")
        plot!(p_beta; xlabel = "Day", ylabel = "β", title = "β(t), $(location), $(beta_function), T = $(T)")

        p_I = plot(1:T, qband(I_draws, 0.5); ribbon = (qband(I_draws, 0.5) .- qband(I_draws, 0.025),
                                                       qband(I_draws, 0.975) .- qband(I_draws, 0.5)),
                   fillalpha = 0.25, lw = 2, color = :steelblue, label = "RW median (95% CrI)")
        scatter!(p_I, 1:T, training_data; ms = 2, color = :black, label = "Training data")
        plot!(p_I; xlabel = "Day", ylabel = "I", title = "Infectious prevalence")

        # Parameter posteriors (true R0 shown; ξ has no true value, prior drawn for comparison)
        p_R0 = histogram(R0_draws; normalize = :pdf, bins = 30, color = :steelblue, alpha = 0.6, label = "Posterior")
        vline!(p_R0, [R0_reproduction]; color = :black, ls = :dash, lw = 2, label = "True R0")
        plot!(p_R0; xlabel = "R0", xlims = (1.2, 6.0), title = "R0")

        xi_draws = vec(Array(chain[@varname(xi)]))
        p_xi = histogram(xi_draws; normalize = :pdf, bins = 30, color = :steelblue, alpha = 0.6, label = "Posterior")
        plot!(p_xi, x -> pdf(truncated(Normal(0, 0.05); lower = 0), x), 0, 0.2; color = :grey, lw = 2, label = "Prior")
        plot!(p_xi; xlabel = "ξ", title = "ξ (RW step SD)")

        p_all = plot(p_beta, p_I, p_R0, p_xi; layout = (2, 2), size = (1100, 750), margin = 4Plots.mm)
        display(p_all)
        safe_savefig(p_all, joinpath(data_dir, "rw_posterior.png"))                           
    #end
#end
