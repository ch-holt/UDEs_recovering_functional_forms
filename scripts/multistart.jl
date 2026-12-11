#========================================================
SCRIPT TO DO MULTISTART AS A POST-PROCESSING STEP
=========================================================#  

using DrWatson
@quickactivate("UDE_FUNCTIONAL_FORMS")

using JLD2
using DataFrames
using CSV
using Statistics

# Call module
using UDE_FUNCTIONAL_FORMS

function summarise_results(sim_name_dir::String, population::Real)

    rows = []
    # Infectious trajectory (row 3 of "prediction") for each seed, used by the multistart selection
    inf_preds = Dict{Any,Vector{Float64}}()
    # Each seed run is stored in simulation_seed=* subfolders
    for sim_folder in readdir(sim_name_dir; join=true)
        !isdir(sim_folder) && continue
        !occursin("simulation_seed=", basename(sim_folder)) && continue

        results_file = joinpath(sim_folder, "results.jld2")
        !isfile(results_file) && continue

        data = JLD2.load(results_file)

        seed            = get(data, "seed",            missing)
        loss_traj_noisy = get(data, "loss_traj_noisy", missing)
        loss_traj_true  = get(data, "loss_traj_true",  missing)
        loss_beta       = get(data, "loss_beta",       missing)
        loss_I_grid     = get(data, "loss_I_grid",     missing)
        val_losses      = get(data, "val_losses",      missing)
        best_val_loss = ismissing(val_losses) ? missing : minimum(val_losses)
        # Jointly estimated noise level (missing for noise=0)
        phi_hat         = get(data, "phi_hat",         missing)
        phi_init        = get(data, "phi_init",        missing)

        # "prediction" is the long-term solve (3 years, row 3 = infectious compartment);
        # check feasibility over the full saved horizon.
        prediction   = get(data, "prediction", missing)
        max_forecast = ismissing(prediction) ? missing : maximum(prediction[3, :])
        feasible     = ismissing(max_forecast) ? missing : (max_forecast <= population)
        ismissing(prediction) || (inf_preds[seed] = vec(prediction[3, :]))

        push!(rows, (
            sim_folder      = basename(sim_folder),
            seed            = seed,
            nmse_traj_noisy = loss_traj_noisy,
            nmse_traj_true  = loss_traj_true,
            nmse_beta       = loss_beta,
            nmse_I_grid     = loss_I_grid,
            best_val_loss   = best_val_loss,
            phi_hat         = phi_hat,
            phi_init        = phi_init,
            max_forecast    = max_forecast,
            feasible        = feasible,
        ))
    end

    df = DataFrame(rows)
    sort!(df, [:seed])


    return df, inf_preds
end


#========================================================
MULTISTART SELECTION: VALIDATION-LOSS THRESHOLD (current rule)
=========================================================#

# seeds_to_keep_selected.jld2 (read by every plot script via MS_SELECTED) keeps every feasible seed whose
# validation loss passes:
#   single-trajectory UDE, noise = 0: best_val_loss < VAL_LOSS_THRESHOLD (best_val_loss is an NMSE)
#   single-trajectory UDE, noise > 0: best_val_loss - (lowest best_val_loss among the feasible seeds) < DNLL_THRESHOLD
#       (best_val_loss is the negative binomial NLL summed over the validation days, so only differences
#        between seeds fitted to the same data mean anything; converged seeds sit on a common floor within
#        ~1-10 of the best seed, seeds where LBFGS stalls sit ~1e2-1e3 above it)
#   behaviour models, noise = 0:      val_I < VAL_LOSS_THRESHOLD and val_c < VAL_LOSS_THRESHOLD
#   behaviour models, noise > 0:      same DeltaNLL rule as the single-trajectory UDE, on the training validation loss
#                                     (NB NLL on the noisy infections + contact NMSE)
# If no seed passes, the single best-ranked seed is kept (used_fallback = true in the file and summary CSV).
const VAL_LOSS_THRESHOLD = 1e-3
const DNLL_THRESHOLD     = 10.0

# Which seeds pass, for single-trajectory UDEs. Returns (passes, rule, threshold); missing/NaN losses never pass.
function single_traj_passes(best_val_loss, noise)
    v = coalesce.(best_val_loss, NaN)
    noise == 0 && return (v .< VAL_LOSS_THRESHOLD, "val_nmse_below_threshold", VAL_LOSS_THRESHOLD)
    finite = filter(isfinite, v)
    passes = isempty(finite) ? falses(length(v)) : (v .- minimum(finite)) .< DNLL_THRESHOLD
    return (passes, "val_nll_within_threshold_of_best", DNLL_THRESHOLD)
end

function select_by_threshold(ranked_seeds, passes)
    keep          = ranked_seeds[passes]
    used_fallback = isempty(keep)
    used_fallback && (keep = ranked_seeds[1:1])
    return (seeds_to_keep = keep, used_fallback = used_fallback)
end

#========================================================
PREVIOUS RULE (not used): ENSEMBLE-MEAN NMSE ELBOW
=========================================================#

# Feasible seeds are ranked by best_val_loss. At each MS limit on MS_GRID we keep the top seeds, average
# their infectious trajectories (ensemble mean) and compute loss_nmse against the training data on the
# validation days (5:5:train_length, as in train_ude_single_dataset). We keep removing seeds while each
# step lowers the NMSE by at least NMSE_DROP_THRESHOLD (relative to the previous grid point), and select
# the MS limit before the first step that does not.
# The threshold is per grid step, so it means something different if the grid or the number of seeds
# changes (above MS = 0.9 each step removes 1% of the seeds).
const MS_GRID             = vcat(collect(0.0:0.1:0.9), collect(0.91:0.01:0.99))
const NMSE_DROP_THRESHOLD = 0.05

# Number of seeds kept at an MS limit (rounding guards against 100*0.3 = 30.000000000000004)
n_kept(n, ms) = n - Int(floor(round(n * ms; digits=8)))

# General elbow rule: `score(kept_seeds)` is the ensemble error of the kept seeds (lower is better)
function select_ms_elbow(ranked_seeds, score; grid=MS_GRID, threshold=NMSE_DROP_THRESHOLD)
    n    = length(ranked_seeds)
    ks   = [n_kept(n, ms) for ms in grid]
    nmse = [score(ranked_seeds[1:k]) for k in ks]

    drops = [(nmse[i] - nmse[i+1]) / nmse[i] for i in 1:length(nmse)-1]
    i     = findfirst(d -> !(d >= threshold), drops)    # !(>=) so a NaN also stops
    sel   = isnothing(i) ? length(nmse) : i

    return (MS_limit = grid[sel], seeds_to_keep = ranked_seeds[1:ks[sel]], nmse = nmse)
end

# Single-trajectory UDE: score = NMSE of the ensemble-mean infectious trajectory on the validation days
select_ms_nmse_elbow(ranked_seeds, inf_preds, data_val, val_tpts; grid=MS_GRID, threshold=NMSE_DROP_THRESHOLD) =
    select_ms_elbow(ranked_seeds, kept -> loss_nmse(mean(inf_preds[s][val_tpts] for s in kept), data_val);
                    grid=grid, threshold=threshold)


# Discover every sim folder that actually exists on disk, rather than hardcoding
# beta/train_length/noise/location combinations
const BETA_FUNCTIONS = Dict("beta_exp" => beta_exp, "beta_rational" => beta_rational, "beta_mixed" => beta_mixed)
# Matches the older names (..._adam=2500_lbfgs=2000_traindata=...) and the current ones without
# _adam/_lbfgs, plus the optional _estphi... and _nseeds=<N> suffixes, e.g.
# UDE_single_beta=beta_exp_traindata=365_noise=0.0_nseeds=1000
const SIM_NAME_RE = r"^(?<prefix>.*?)UDE_single_beta=(?<beta>[a-zA-Z_]+?)(?:_adam=(?<adam>\d+)_lbfgs=(?<lbfgs>\d+))?_traindata=(?<traindata>\d+)_noise=(?<noise>[\d.]+)(?<estphi>_estphi(?:_[a-z0-9_]+)?)?(?:_nseeds=(?<nseeds>\d+))?$"

# Extra-seed runs (_nseeds=<N>) are processed once per seed cap: only seeds 1..cap are used, and every
# file written for that cap carries the suffix _nseeds=<cap> (e.g. seeds_to_keep_MS=0.3_nseeds=100.jld2,
# seeds_to_keep_selected_nseeds=100.jld2), so cohorts of 100, 500, ... seeds can be compared from one folder.
# Caps above N are skipped; N itself is always included. Other sims use every seed and no suffix.
const SEED_CAPS = [100, 500]

sims_root = datadir("exp_pro", "sims", "ude_single")
feasibility_rows = []
selection_rows   = []

for sim in sort(readdir(sims_root))
    m = match(SIM_NAME_RE, sim)
    isnothing(m) && continue
    !haskey(BETA_FUNCTIONS, m[:beta]) && continue

    beta_function = m[:beta]
    train_length  = parse(Int, m[:traindata])
    noise         = parse(Float64, m[:noise])
    sim_root_dir  = joinpath(sims_root, sim)
    # Seed caps for this sim: nothing = all seeds, no suffix
    n_launched = isnothing(m[:nseeds]) ? nothing : parse(Int, m[:nseeds])
    seed_caps  = isnothing(n_launched) ? [nothing] : sort(unique(vcat(filter(<=(n_launched), SEED_CAPS), n_launched)))

    for loc_folder in sort(readdir(sim_root_dir))
        !isdir(joinpath(sim_root_dir, loc_folder)) && continue
        !startswith(loc_folder, "synthetic_") && continue
        location = replace(loc_folder, "synthetic_" => "")
        !haskey(POPULATION, location) && continue

        println("Processing beta: $(beta_function), location: $(location), train_length: $(train_length), noise: $(noise)")

        sim_name_dir = joinpath(sim_root_dir, loc_folder)
        population   = POPULATION[location]

        df_all, inf_preds = summarise_results(sim_name_dir, population)
        if nrow(df_all) == 0
            println("No seed results found in $(sim_name_dir), skipping.")
            continue
        end
        out_path = joinpath(sim_name_dir, "results_summary.csv")
        CSV.write(out_path, df_all)
        println("Saved summary to: $out_path")

        # Validation data for the ensemble NMSE reported in the selection summary (the same for every seed cap)
        val_tpts = 5:5:train_length
        data_val = JLD2.load(datadir("exp_pro", "synthetic_data", "synthetic_trajectories_HQ_$(beta_function)",
                                     "synthetic_$(location)", "noise=$(noise).jld2"), "infectious")[val_tpts]

        for cap in seed_caps
            cap_suffix = isnothing(cap) ? "" : "_nseeds=$(cap)"
            df = isnothing(cap) ? df_all : df_all[df_all.seed .<= cap, :]
            isnothing(cap) || println("  Seed cap $(cap): $(nrow(df)) seed(s)")

            # First check forecasts over the full 3-year horizon are reasonable (i.e. less than the population size).
            # Seeds with missing predictions are treated as infeasible (can't verify them), and are
            # dropped here so they never enter the val-loss-based multistart cut below.
            n_rows_before    = nrow(df)
            feasible_mask    = coalesce.(df.feasible, false)
            infeasible_seeds = df[.!feasible_mask, :seed]
            df               = df[feasible_mask, :]
            n_infeasible     = n_rows_before - nrow(df)
            pct_infeasible   = 100 * n_infeasible / n_rows_before
            println("Removed $(n_infeasible) infeasible seed(s) " *
                    "(max_forecast > population=$(population)): $(infeasible_seeds)")

            push!(feasibility_rows, (
                sim_name       = sim,
                beta           = beta_function,
                train_length   = train_length,
                noise          = noise,
                location       = location,
                seed_cap       = something(cap, missing),
                n_seeds        = n_rows_before,
                n_infeasible   = n_infeasible,
                pct_infeasible = pct_infeasible,
            ))

            # Sort by validation loss (ascending) once
            sort!(df, :best_val_loss, rev=false)
            n_rows = size(df, 1)

            if n_rows == 0
                println("No feasible seeds remain in $(sim_name_dir), skipping multistart cuts.")
                continue
            end

            for MS_limit in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
                seeds_to_keep_path = joinpath(sim_name_dir, "seeds_to_keep_MS=$(MS_limit)$(cap_suffix).jld2")
                if isfile(seeds_to_keep_path)
                    println("Already have $seeds_to_keep_path, skipping.")
                    continue
                end

                n_rows_MS     = Int(floor(n_rows * MS_limit))
                seeds_to_keep = df[1:end-n_rows_MS, :seed]

                @save seeds_to_keep_path seeds_to_keep
                println("Saved usable seeds to: $seeds_to_keep_path")
            end

            # Select seeds by validation loss: NMSE < 1e-3 (noise = 0) or NLL within 10 of the best seed (noise > 0)
            # (always rerun, so a changed rule never leaves a stale file)
            passes, selection_rule, val_loss_threshold = single_traj_passes(df.best_val_loss, noise)
            sel = select_by_threshold(df.seed, passes)

            seeds_to_keep = sel.seeds_to_keep
            used_fallback = sel.used_fallback
            selected_path = joinpath(sim_name_dir, "seeds_to_keep_selected$(cap_suffix).jld2")
            @save selected_path seeds_to_keep used_fallback selection_rule val_loss_threshold
            println("Selected $(length(seeds_to_keep)) of $(n_rows) seeds ($(selection_rule), threshold $(val_loss_threshold)" *
                    (used_fallback ? ", none passed: kept best seed" : "") * "), saved to: $(selected_path)")

            # Ensemble-mean infectious NMSE on the validation days, for reference
            ens_nmse(kept) = loss_nmse(mean(inf_preds[s][val_tpts] for s in kept), data_val)
            push!(selection_rows, (
                sim_name           = sim,
                beta               = beta_function,
                train_length       = train_length,
                noise              = noise,
                location           = location,
                seed_cap           = something(cap, missing),
                n_feasible         = n_rows,
                n_seeds_selected   = length(seeds_to_keep),
                pct_seeds_selected = 100 * length(seeds_to_keep) / n_rows,
                used_fallback      = used_fallback,
                selection_rule     = selection_rule,
                val_loss_threshold = val_loss_threshold,
                nmse_all           = ens_nmse(df.seed),
                nmse_selected      = ens_nmse(seeds_to_keep),
            ))
        end
    end
end

# Selected MS limit for every dataset
if !isempty(selection_rows)
    selection_out_path = datadir("exp_pro", "ms_selection_summary.csv")
    CSV.write(selection_out_path, DataFrame(selection_rows))
    println("\nSaved multistart selections ($(length(selection_rows)) datasets) to: $(selection_out_path)")
end

# Only write the ude_single summary if any ude_single folders were processed
if !isempty(feasibility_rows)
    feasibility_df = DataFrame(feasibility_rows)
    sort!(feasibility_df, :pct_infeasible, rev=true)
    feasibility_out_path = datadir("exp_pro", "feasibility_summary.csv")
    CSV.write(feasibility_out_path, feasibility_df)
    println("\nSaved feasibility summary ($(nrow(feasibility_df)) combos) to: $(feasibility_out_path)")
end


#========================================================
MULTISTART FOR THE BEHAVIOURAL UDES (ude_behaviour_model1 and ude_behaviour_model2)
=========================================================#

# Behaviour sim folders, e.g. UDE_behaviour_model1_contact=contacts_exp_traindata=365_noise=0.0_dI=N0_c_loss_norm
# or UDE_behaviour_model2_contact=contacts_exp_traindata=365_noise=0.0_dI=N0_c=c0_c_loss_norm_reinit
const BEHAVIOUR_MODELS = ["ude_behaviour_model1", "ude_behaviour_model2"]
const BEHAVIOUR_SIM_NAME_RE = r"^UDE_behaviour_model(?<model>[12])_contact=(?<contact>contacts_(exp|rational|mixed))_traindata=(?<traindata>\d+)_noise=(?<noise>[\d.]+)_dI=(?<dI>none|N0)(?<suffix>.*)$"

function summarise_behaviour_results(sim_name_dir::String, location::String, contact::String, train_length::Int)

    # Noise-free ground truth for this location
    beta_name = replace(contact, "contacts" => "beta")
    I_true = JLD2.load(datadir("exp_pro", "synthetic_data", "synthetic_trajectories_HQ_$(beta_name)",
                               "synthetic_$(location)", "noise=0.0.jld2"))["infectious"]
    c_true = JLD2.load(datadir("exp_pro", "synthetic_data", "synthetic_contact_trajectories_HQ", "ground_truth_$(contact)",
                               "location_$(location)", "synthetic_$(contact)_$(location)_over_time.jld2"))["contact"]

    # Same validation days as train_ude_single_dataset
    val_tpts   = 5:5:train_length
    population = POPULATION[location]

    rows = []
    # Infectious and contact predictions on the validation days for each feasible seed (ensemble NMSE in the selection summary)
    val_preds = Dict{Any, NamedTuple}()
    for sim_folder in readdir(sim_name_dir; join=true)
        !isdir(sim_folder) && continue
        !occursin("simulation_seed=", basename(sim_folder)) && continue

        results_file = joinpath(sim_folder, "results.jld2")
        !isfile(results_file) && continue

        # Only read the keys we need (much faster than loading every seed in full)
        seed, prediction, solve_failed, val_losses, phi_hat = jldopen(results_file, "r") do file
            file["seed"], file["prediction"], haskey(file, "solve_failed") ? file["solve_failed"] : false,
            haskey(file, "val_losses") ? file["val_losses"] : missing, haskey(file, "phi_hat") ? file["phi_hat"] : missing
        end
        # Training validation loss (noise > 0: NB NLL on the noisy infections + contact NMSE), as in the single-trajectory UDE
        best_val_loss = (ismissing(val_losses) || isempty(val_losses)) ? missing : minimum(val_losses)

        # Feasible if the long-term solve finished and the 3-year forecast stays below the population
        # (NaN padding from a failed solve makes the maximum NaN, which also counts as infeasible)
        max_forecast = maximum(prediction[3, :])
        feasible     = !solve_failed && max_forecast <= population

        # Validation NMSEs recomputed from the saved prediction, each normalised by its own data range
        val_I = feasible ? loss_nmse(prediction[3, val_tpts], I_true[val_tpts]) : missing
        val_c = feasible ? loss_nmse(prediction[6, val_tpts], c_true[val_tpts]) : missing
        feasible && (val_preds[seed] = (I = prediction[3, val_tpts], c = prediction[6, val_tpts]))

        push!(rows, (
            sim_folder   = basename(sim_folder),
            seed         = seed,
            solve_failed = solve_failed,
            max_forecast = max_forecast,
            feasible     = feasible,
            val_I        = val_I,
            val_c        = val_c,
            best_val_loss = best_val_loss,
            phi_hat      = phi_hat,
        ))
    end

    df = DataFrame(rows)
    nrow(df) > 0 && sort!(df, [:seed])

    # Validation-day data the ensemble NMSE in the selection summary is scored against
    val_data = (I = I_true[val_tpts], c = c_true[val_tpts])

    return df, val_preds, val_data
end

# Behaviour ensemble score: the seeds are ranked on val_I + val_c, so the ensemble is scored on both data
# streams too: NMSE of the ensemble-mean infectious trajectory plus NMSE of the ensemble-mean contacts
behaviour_ensemble_nmse(kept, val_preds, val_data) =
    loss_nmse(mean(val_preds[s].I for s in kept), val_data.I) + loss_nmse(mean(val_preds[s].c for s in kept), val_data.c)

behaviour_feasibility_rows = []
behaviour_selection_rows   = []

for model_name in BEHAVIOUR_MODELS, sim in (isdir(datadir("exp_pro", "sims", model_name)) ? sort(readdir(datadir("exp_pro", "sims", model_name))) : String[])
    behaviour_root = datadir("exp_pro", "sims", model_name)
    m = match(BEHAVIOUR_SIM_NAME_RE, sim)
    isnothing(m) && continue
    # The model number in the folder name must match the model folder it sits in
    "ude_behaviour_model$(m[:model])" == model_name || continue

    noise = parse(Float64, m[:noise])
    contact      = String(m[:contact])
    train_length = parse(Int, m[:traindata])
    sim_root_dir = joinpath(behaviour_root, sim)

    for loc_folder in sort(readdir(sim_root_dir))
        !isdir(joinpath(sim_root_dir, loc_folder)) && continue
        !startswith(loc_folder, "synthetic_") && continue
        location = replace(loc_folder, "synthetic_" => "")
        !haskey(POPULATION, location) && continue

        println("Processing $(sim), location: $(location)")

        sim_name_dir = joinpath(sim_root_dir, loc_folder)
        df, val_preds, val_data = summarise_behaviour_results(sim_name_dir, location, contact, train_length)
        if nrow(df) == 0
            println("No seed results found in $(sim_name_dir), skipping.")
            continue
        end
        CSV.write(joinpath(sim_name_dir, "results_summary.csv"), df)

        n_saved      = nrow(df)
        n_failed     = count(df.solve_failed)
        n_infeasible = count(.!df.feasible)
        df_feasible  = df[df.feasible, :]
        println("Saved $(n_saved) seed(s): $(n_failed) solve failed, $(n_infeasible) infeasible in total")

        push!(behaviour_feasibility_rows, (
            model          = model_name,
            sim_name       = sim,
            location       = location,
            n_saved        = n_saved,
            n_solve_failed = n_failed,
            n_infeasible   = n_infeasible,
            pct_infeasible = 100 * n_infeasible / n_saved,
        ))

        nrow(df_feasible) == 0 && (println("No feasible seeds remain, skipping multistart cuts."); continue)

        # noise = 0: rank on both data streams, sum of the infection and contact validation NMSEs (ascending)
        # noise > 0: rank on the training validation loss (NB NLL on noisy infections + contact NMSE), as the single-trajectory UDE
        rank_score = noise == 0 ? df_feasible.val_I .+ df_feasible.val_c : coalesce.(df_feasible.best_val_loss, Inf)
        ranked = df_feasible[sortperm(rank_score), :]
        n_rows = nrow(ranked)

        for MS_limit in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            seeds_to_keep_path = joinpath(sim_name_dir, "seeds_to_keep_MS=$(MS_limit).jld2")
            if isfile(seeds_to_keep_path)
                println("Already have $seeds_to_keep_path, skipping.")
                continue
            end

            n_rows_MS     = Int(floor(n_rows * MS_limit))
            seeds_to_keep = ranked[1:end-n_rows_MS, :seed]

            @save seeds_to_keep_path seeds_to_keep
            println("Saved usable seeds to: $seeds_to_keep_path")
        end

        # Select seeds (always rerun, so a changed rule never leaves a stale file):
        #   noise = 0: val_I and val_c both below VAL_LOSS_THRESHOLD
        #   noise > 0: same DeltaNLL rule as the single-trajectory UDE (best_val_loss within DNLL_THRESHOLD of the best seed)
        if noise == 0
            passes = (ranked.val_I .< VAL_LOSS_THRESHOLD) .& (ranked.val_c .< VAL_LOSS_THRESHOLD)
            selection_rule, val_loss_threshold = "val_I_and_val_c_nmse_below_threshold", VAL_LOSS_THRESHOLD
        else
            passes, selection_rule, val_loss_threshold = single_traj_passes(ranked.best_val_loss, noise)
        end
        sel = select_by_threshold(ranked.seed, passes)

        seeds_to_keep = sel.seeds_to_keep
        used_fallback = sel.used_fallback
        selected_path = joinpath(sim_name_dir, "seeds_to_keep_selected.jld2")
        @save selected_path seeds_to_keep used_fallback selection_rule val_loss_threshold
        println("Selected $(length(seeds_to_keep)) of $(n_rows) seeds ($(selection_rule), threshold $(val_loss_threshold)" *
                (used_fallback ? ", none passed: kept best seed" : "") * "), saved to: $(selected_path)")

        push!(behaviour_selection_rows, (
            model              = model_name,
            sim_name           = sim,
            location           = location,
            noise              = noise,
            train_length       = train_length,
            n_feasible         = n_rows,
            n_seeds_selected   = length(seeds_to_keep),
            pct_seeds_selected = 100 * length(seeds_to_keep) / n_rows,
            used_fallback      = used_fallback,
            selection_rule     = selection_rule,
            val_loss_threshold = val_loss_threshold,
            nmse_all           = behaviour_ensemble_nmse(ranked.seed, val_preds, val_data),
            nmse_selected      = behaviour_ensemble_nmse(seeds_to_keep, val_preds, val_data),
        ))
    end
end

# Selected MS limit for every behaviour dataset
if !isempty(behaviour_selection_rows)
    behaviour_selection_out_path = datadir("exp_pro", "ms_selection_summary_behaviour.csv")
    CSV.write(behaviour_selection_out_path, DataFrame(behaviour_selection_rows))
    println("\nSaved behaviour multistart selections ($(length(behaviour_selection_rows)) datasets) to: $(behaviour_selection_out_path)")
end

if !isempty(behaviour_feasibility_rows)
    behaviour_feasibility_df = DataFrame(behaviour_feasibility_rows)
    behaviour_feasibility_out_path = datadir("exp_pro", "feasibility_summary_behaviour.csv")
    CSV.write(behaviour_feasibility_out_path, behaviour_feasibility_df)
    println("\nSaved behaviour feasibility summary ($(nrow(behaviour_feasibility_df)) combos) to: $(behaviour_feasibility_out_path)")
end

