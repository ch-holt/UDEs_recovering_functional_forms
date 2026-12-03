#========================================================
SCRIPT TO FIT A CONSTANT BETA TO THE ODE
=========================================================#  

using DrWatson
@quickactivate("UDE_FUNCTIONAL_FORMS")
using Lux
using ComponentArrays
using DataFrames
using Zygote
using Optimisers
using DifferentialEquations
using Plots
using JLD2
using Optimization
using OptimizationOptimJL
using SciMLSensitivity
using Random

# Call module
using UDE_FUNCTIONAL_FORMS

#========================================================
DEFINE HYPERPARAMETERS
=========================================================#

# Two sweeps, matching _research/present_results_noise.jl and
# _research/present_results_trainlength.jl exactly, each run for all three
# beta functional forms:
#   - noise sweep:        train_length=365, noise in NOISE_LEVELS
#   - train_length sweep: noise=0.0,        train_length in TRAIN_LENGTHS
# over every location that has the matching UDE run on disk.
# sim_name already encodes beta=/traindata=/noise=, so each combo lands under
# its own name automatically.
const NOISE_LEVELS  = [0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4]
const TRAIN_LENGTHS = [7, 14, 21, 28, 35, 42, 49, 56, 60, 63, 70, 77, 84, 91, 100, 125, 150, 175, 200, 365]

# Baseline is a fixed, arm-independent reference (a single constant-beta fit
# per location/beta-form/train_length/noise), shared by every solver arm
# being compared. Tsit5 — the original solver baseline was always fit with
# (proven fast: ~2s/location locally, vs. Vern7's 35+ hour estimate on the
# HPC), refit here against the new synthetic_trajectories_HQ_ ground truth
# so baseline's fit target matches what every arm is actually scored
# against (the pre-existing local baseline predates even the _RB_ data).
const BASELINE_SOLVER = Tsit5()

# Every location is tried, but a baseline is only fitted where the matching
# UDE run exists on disk (see the skip at the top of the location loop).
const BASELINE_LOCATIONS = sort(collect(keys(POPULATION)))

# Starting point for the noisy (negative binomial) fits: the lowest-NLL point
# on a log-spaced (beta0, phi) grid. Grid ranges are wide on purpose — the
# fitted phi absorbs the constant-beta model's misfit as well as the
# observation noise, so it can sit well above the true noise level.
const GRID_BETA0 = exp.(range(log(0.01), log(3.0); length=40))
const GRID_PHI   = exp.(range(log(1e-3), log(1e2); length=21))

# Diagnostic plots are secondary: if one fails to render (e.g. a GR layout error), print a
# warning and carry on, so the fit is still saved (results.jld2 is written after the plots)
function safe_savefig(p, path)
    try
        savefig(p, path)
    catch e
        println("WARNING: plot not saved ($(basename(path))): ", first(sprint(showerror, e), 200))
    end
end

function grid_start_negbin(predict_log, training_data, u0, noise)
    tpts = eachindex(training_data)
    best_l, best_p = Inf, nothing
    for b in GRID_BETA0, phi in GRID_PHI
        p = ComponentArray(log_beta0 = log(b), log_phi = log(phi))
        l = loss_ude(p, predict_log, training_data, u0, tpts, noise)
        if isfinite(l) && l < best_l
            best_l, best_p = l, p
        end
    end
    isnothing(best_p) && error("No finite NLL anywhere on the (beta0, phi) start grid")
    println("Grid start: beta0 = $(exp(best_p.log_beta0)), phi = $(exp(best_p.log_phi)), NLL = $(best_l)")
    return best_p
end

sweep_combos = vcat(
    [(train_length=365, noise=n) for n in NOISE_LEVELS],
    [(train_length=tl, noise=0.0) for tl in TRAIN_LENGTHS if tl != 365],
)

for (train_length, noise) in sweep_combos
    # Define the timespan for the ODE solver
    tspan = [1, train_length]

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


    for location in BASELINE_LOCATIONS, beta_function = [beta_exp, beta_mixed, beta_rational]
        # Baseline is arm-independent, so it's only gated on the shared
        # ground-truth data existing (not on any one arm's UDE run) — see
        # BASELINE_SOLVER above.
        isfile(datadir("exp_pro", "synthetic_data", "synthetic_trajectories_HQ_$(beta_function)", "synthetic_$(location)", "noise=$(noise).jld2")) || continue

        model_name = "baseline_single"
        # Production name: fixed settings (optimiser iterations, solver) are not in the folder name
        sim_name = "baseline_single_beta=$(beta_function)_traindata=$(train_length)_noise=$(noise)"
        println("Running simulation for location: $(location), beta=$(beta_function), train_length=$(train_length), noise=$(noise)")

        loc_foldername = "synthetic_$(location)"
        data_dir = datadir("exp_pro", "sims", model_name, sim_name, loc_foldername)
        if isfile(joinpath(data_dir, "results.jld2"))
            println("Simulation already exists for $(location) with noise=$(noise) and beta=$(beta_function). Skipping...")
            continue
        end
        mkpath(data_dir)
        #========================================================
        LOAD DATA
        =========================================================#

        dataset = JLD2.load(datadir("exp_pro", "synthetic_data","synthetic_trajectories_HQ_$(beta_function)", "synthetic_$(location)", "noise=$(noise).jld2"))
        true_dataset = noise == 0 ? dataset : JLD2.load(datadir("exp_pro", "synthetic_data","synthetic_trajectories_HQ_$(beta_function)", "synthetic_$(location)", "noise=0.0.jld2"))

        local data = dataset["infectious"]
        local training_data = data[1:train_length]
        local true_data = true_dataset["infectious"]
        local days = dataset["days"]

        local population = POPULATION[location]
        local prevalence = PREVALENCE[location]
        local delta = DELTA[location]
        local R0_reproduction = R0_REPRODUCTION[location]
        local zeta = ZETA[location]

        # Derive other parameters
        local beta0 = R0_reproduction * (gamma + delta)
        local I0 = max(1.0, prevalence * population)
        local S0 = population - E0 - I0 - R0_recovered - D0

        # Define initial state
        local u0 = [S0, E0, I0, R0_recovered, D0]

        # Define parameter to be optimised
        p_init = ComponentArray(beta0 = beta0)

        prob = ODEProblem(make_seird_baseline(sigma, gamma, delta), u0, tspan, p_init)
        predict_ude = make_predict_ude(prob, train_length, BASELINE_SOLVER, states=3)

        if noise == 0
            # NMSE loss, beta0 only (unchanged from the original baseline)
            beta0_hat, train_losses, elapsed = train_baseline_single_dataset(p_init, predict_ude, training_data, u0, noise; maxiters_adam=maxiters_adam, maxiters_lbfgs=maxiters_lbfgs, adam_learning_rate=adam_learning_rate)
        else
            # Negative binomial NLL with r = 1/phi^2: phi is estimated jointly
            # with beta0, as in the UDE — the true noise level is never given
            # to either model. Both are fitted on the log scale: with beta0
            # unconstrained, LBFGS steps into beta0 < 0, where the ODE output
            # is meaningless and the NLL flattens out as phi -> infinity, so
            # the fit ran off to beta0 ~ -5, phi ~ 1e10. Even on the log scale
            # there is a near-flat region at beta0 -> 0, phi -> infinity (no
            # epidemic, all of the data put down to noise) where the optimiser
            # stalls with a worse NLL than the real optimum, so the start is the
            # best point on a coarse (beta0, phi) grid rather than a fixed guess.
            predict_log = (p, u) -> predict_ude(ComponentArray(beta0 = exp(p.log_beta0)), u)
            p_init_log  = grid_start_negbin(predict_log, training_data, u0, noise)
            p_log_hat, train_losses, elapsed = train_baseline_single_dataset(p_init_log, predict_log, training_data, u0, noise; maxiters_adam=maxiters_adam, maxiters_lbfgs=maxiters_lbfgs, adam_learning_rate=adam_learning_rate)
            # Back to (beta0, log_phi) for the uncertainty, forecast and saved results
            beta0_hat = ComponentArray(beta0 = exp(p_log_hat.log_beta0), log_phi = p_log_hat.log_phi)
        end

        #========================================================
        UNCERTAINTY ON beta0 (Laplace / delta-method approximation)
        =========================================================#

        uncertainty = beta0_uncertainty(beta0_hat, predict_ude, training_data, u0, noise)
        phi_hat = noise == 0 ? missing : exp(beta0_hat.log_phi)
        println("beta0_hat = $(uncertainty.beta0_hat), 95% CI = [$(uncertainty.ci_lower), $(uncertainty.ci_upper)], phi_hat = $(phi_hat) (true noise = $(noise))")

        #========================================================
        SET UP OUTPUT DIRECTORIES
        =========================================================#

        plot_dir = plotsdir("sims", model_name, sim_name, loc_foldername)
        if !isdir(plot_dir)
            mkpath(plot_dir)
        end

        #========================================================
        TRAINING LOSS PLOT
        =========================================================#

        loss_plot = plot(train_losses, yscale=:log10, xlabel="Iteration", ylabel="Loss (log scale)",
            title="Training loss across iterations", label="Train", legend=:topright)
        safe_savefig(loss_plot, joinpath(plot_dir, "training_loss_plot.png"))

        #========================================================
        LONG-TERM FORECAST
        =========================================================#

        long_term_prob = remake(prob, p = beta0_hat, tspan = (1.0, 3*365.0), u0 = u0)
        long_term_pred = solve(long_term_prob, BASELINE_SOLVER, saveat=1, dense=false)

        x_hat = long_term_pred[3, 1:length(data)]
        nT = length(x_hat)

        #========================================================
        TRAJECTORY PLOT
        =========================================================#

        loss_traj_noisy = loss_nmse(x_hat, data)
        loss_traj_true = loss_nmse(x_hat, true_data)

        # Propagate the beta0 CI through the ODE, so the trajectory plot shows what the
        # uncertainty on beta0 implies for the epidemic curve itself, not just the parameter.
        lower_prob = remake(prob, p = ComponentArray(beta0 = uncertainty.ci_lower), tspan = (1.0, 3*365.0), u0 = u0)
        upper_prob = remake(prob, p = ComponentArray(beta0 = uncertainty.ci_upper), tspan = (1.0, 3*365.0), u0 = u0)
        x_lower = solve(lower_prob, BASELINE_SOLVER, saveat=1, dense=false)[3, 1:length(data)]
        x_upper = solve(upper_prob, BASELINE_SOLVER, saveat=1, dense=false)[3, 1:length(data)]

        traj_lo = min.(x_lower, x_upper)
        traj_hi = max.(x_lower, x_upper)
        traj_ribbon = (max.(x_hat .- traj_lo, 0.0), max.(traj_hi .- x_hat, 0.0))

        traj_plot = plot(days[1:length(data)], data[1:length(data)], color=:black, markersize=2, label="Noisy data",
            xlabel="Day", ylabel="Infectious individuals", title="Infectious trajectory for $(location)", legend=:topright)
        plot!(traj_plot, days[1:length(true_data)], true_data, color=:gray, linestyle=:dash, linewidth=2, label="True trajectory")
        plot!(traj_plot, days[1:length(data)], x_hat, ribbon=traj_ribbon, fillalpha=0.2, color=:red, linewidth=2, label="Predicted trajectory (95% CI)")
        annotate!(traj_plot, days[round(Int, length(data)/2)], maximum(data), text("NMSE (vs truth): $(round(loss_traj_true, sigdigits=3))", :black))

        safe_savefig(traj_plot, joinpath(plot_dir, "traj_plot.png"))

        #========================================================
        BETA COMPARISON PLOT (flat line vs true time-varying beta)
        =========================================================#

        beta_traj = fill(beta0_hat.beta0, nT)
        true_beta = beta_function(location, true_data)

        loss_beta = loss_nmse(beta_traj, true_beta)

        beta_plot = plot(days[1:nT], true_beta[1:nT], color=:blue, linewidth=2, label="True beta",
            xlabel="Day", ylabel="Beta", title="Beta trajectory for $(location)", legend=:topright)
        hspan!(beta_plot, [uncertainty.ci_lower, uncertainty.ci_upper], color=:red, alpha=0.15, label="95% CI")
        plot!(beta_plot, days[1:nT], beta_traj, color=:red, linewidth=2, label="Fitted constant beta0")
        annotate!(beta_plot, days[round(Int, nT/2)], maximum(true_beta), text("NMSE: $(round(loss_beta, sigdigits=3))", :black))

        safe_savefig(beta_plot, joinpath(plot_dir, "beta_plot.png"))

        #========================================================
        BETA vs I/N PLOTS (constant beta0 vs true functional beta)
        =========================================================#

        I_grid = collect(range(0, 1; length=1000))
        nI = length(I_grid)

        true_beta_against_xhat = beta_function(location, I_grid .* population)
        y_hat = fill(beta0_hat.beta0, nI)

        loss_I_grid = loss_nmse(y_hat, true_beta_against_xhat)

        # Identify I/N positions in the true trajectory where beta is minimum and maximum
        observed_I_over_N = true_data ./ population
        idx_beta_min = argmin(true_beta)
        idx_beta_max = argmax(true_beta)
        x_at_beta_min = observed_I_over_N[idx_beta_min]
        x_at_beta_max = observed_I_over_N[idx_beta_max]

        beta_against_xhat_plot = plot(I_grid, true_beta_against_xhat, color=:blue, linewidth=2, label="True beta",
            xlabel="I/N", ylabel="Beta", title="Beta vs I/N for $(location)", legend=:topright)
        hspan!(beta_against_xhat_plot, [uncertainty.ci_lower, uncertainty.ci_upper], color=:red, alpha=0.15, label="95% CI")
        plot!(beta_against_xhat_plot, I_grid, y_hat, color=:red, linewidth=2, label="Fitted constant beta0")
        vline!(beta_against_xhat_plot, [x_at_beta_min], linestyle=:dot, color=:black, linewidth=2, label=false)
        vline!(beta_against_xhat_plot, [x_at_beta_max], linestyle=:dot, color=:gray40, linewidth=2, label=false)
        annotate!(beta_against_xhat_plot, I_grid[round(Int, nI/2)], maximum(true_beta_against_xhat), text("NMSE: $(round(loss_I_grid, sigdigits=3))", :black))

        safe_savefig(beta_against_xhat_plot, joinpath(plot_dir, "beta_against_xhat_plot.png"))

        # Restrict to the I/N region actually visited during training
        train_I = true_data[1:train_length]
        train_I_over_N = train_I ./ population
        y_hat_train = fill(beta0_hat.beta0, train_length)
        true_beta_train = beta_function(location, train_I)

        loss_I_train = loss_nmse(y_hat_train, true_beta_train)

        beta_against_train_plot = plot(train_I_over_N, true_beta_train, color=:blue, linewidth=2, label="True beta",
            xlabel="I/N", ylabel="Beta", title="Beta vs I/N (training region, $(location))", legend=:outertopright)
        hspan!(beta_against_train_plot, [uncertainty.ci_lower, uncertainty.ci_upper], color=:red, alpha=0.15, label="95% CI")
        plot!(beta_against_train_plot, train_I_over_N, y_hat_train, color=:red, linewidth=2, label="Fitted constant beta0")
        annotate!(beta_against_train_plot, train_I_over_N[round(Int, train_length/2)], maximum(true_beta_train),
            text("NMSE: $(round(loss_I_train, sigdigits=3))", :black))

        safe_savefig(beta_against_train_plot, joinpath(plot_dir, "beta_against_xhat_train_plot.png"))

        #========================================================
        SAVE RESULTS
        =========================================================#

        JLD2.save(joinpath(data_dir, "results.jld2"),
            "beta0_hat", beta0_hat.beta0, "se_beta0", uncertainty.se_beta0,
            "ci_lower", uncertainty.ci_lower, "ci_upper", uncertainty.ci_upper,
            "phi_init", noise == 0 ? missing : exp(p_init_log.log_phi), "phi_hat", phi_hat,
            "train_losses", train_losses,
            "prediction", Array(long_term_pred), "beta_prediction", beta_traj, "days", days, "noise", noise,
            "loss_traj_noisy", loss_traj_noisy, "loss_traj_true", loss_traj_true, "loss_beta", loss_beta,"loss_I_grid", loss_I_grid, "loss_I_train", loss_I_train,
            "elapsed_seconds", elapsed)

        println("Finished baseline run: $(location)")
    end
end