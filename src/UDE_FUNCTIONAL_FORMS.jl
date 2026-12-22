
module UDE_FUNCTIONAL_FORMS

using DrWatson
using JLD2
using ComponentArrays
using Zygote
using Optimization
using Lux
using DifferentialEquations
using Optimisers
using Optim
using MLJ
using SymbolicRegression
using SymbolicUtils
using DataFrames
using Plots
using ForecastBaselines
using Statistics
using Random
using Distributions
using ForwardDiff
using SpecialFunctions

const _ground_truth = JLD2.load(datadir("exp_raw", "estimated_ground_truth_parameters.jld2"))
const POPULATION = _ground_truth["POPULATION"]
const PREVALENCE = _ground_truth["PREVALENCE"]
const R0_REPRODUCTION = _ground_truth["R0_REPRODUCTION"]
const DELTA = _ground_truth["DELTA"]
const ZETA = _ground_truth["ZETA"]
const C0 = _ground_truth["C0"]

include("ode_model.jl")
include("neural_network.jl")
include("loss.jl")
include("beta_functions.jl")
include("utils.jl")
include("data_loading.jl")
include("training.jl")
include("symbolic_regression.jl")
include("plotting.jl")
include("crps.jl")

export make_seird_functional, run_seird_functional_form, make_seird_nn, make_predict_ude, make_seird_sr, make_seird_baseline
export solver_diagnostics
export make_seird_nn_behaviour_model1, make_seird_nn_behaviour_model2
export build_neural_network
export loss_ude, loss_ude_behaviour, regularisation, loss_nmse, combined_loss_ude_adam, combined_loss_ude_lbfgs
export beta_exp, beta_rational, beta_mixed, contacts_exp, contacts_rational, contacts_mixed
export add_neg_bin_noise, add_gamma_noise, add_normal_noise, extract_best_ude, format_equation_sigfigs, extract_ude, get_seed_folders, seeds_file, MS_SELECTED, find_peak
export train_ude_single_dataset, train_ude_multiple_datasets
export train_constant_baseline_dataset, beta0_uncertainty
export load_trajectories
export build_sr_inputs, run_symbolic_regression
export plot_ensemble_summary
export POPULATION, PREVALENCE, R0_REPRODUCTION, DELTA, ZETA, C0

end