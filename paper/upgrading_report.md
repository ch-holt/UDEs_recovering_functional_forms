---
title: "Learning the behavioural response to epidemics to improve forecasting: a hybrid mechanistic-machine learning approach using universal differential equations"
author: Charlotte Holt
bibliography: references.bib
csl: vancouver.csl
geometry: margin=2.5cm
---

## Abstract

Behavioural responses shape disease spread, however, lack of understanding of behavioural-disease interplay is preventing us from making better forecasts, despite having abundant behavioural data. Epidemic models make imprecise forecasts by failing to account for behavioural change. Integrating behaviour directly into models offers a solution, however, doing so is mathematically complex. Attempts to integrate behaviour into epidemiological models are often heuristic and limited, requiring strong assumptions, and do not leverage behavioural data. Additionally, behavioural responses vary across contexts, so methods must be flexible enough to incorporate real-time behavioural data and adapt to evolving outbreak conditions.

Machine learning (ML) methods can ingest high-dimensional data to learn underlying relationships in a data-driven approach. Hybrid mechanistic-ML models integrate established theory, maintaining interpretability, while allowing unknown processes to be learned by ML methods. Despite the theoretical appeal, applications in epidemiology are underexplored.

Universal differential equations (UDEs) embed neural networks (NNs) within differential equation systems and offer a natural method for integrating behavioural data into mechanistic models.

This PhD aims to recover an underlying behavioural response to an epidemic from high-dimensional behavioural data and explore whether this learned behaviour-disease interplay can improve forecasting. This is investigated using UDEs and symbolic regression (SR). UDEs combine established transmission dynamics via a compartmental model, with NNs that ingest high-dimensional behavioural data to learn unknown relationships. SR reconstructs relationships from observed data. Coupling UDEs with SR allows us to recover interpretable analytical forms for the learned behavioural dynamics.

This study will use COVID-19 data, particularly the large behavioural survey, CoMix. First, we investigate whether a UDE can correctly recover a behavioural response in a synthetic data experiment. Second, we assess whether integrating CoMix behavioural data can improve our forecasts. Finally, we test transferability of learned behavioural responses across locations.

# 0. Introduction

## 0.1 Mathematical modelling of infectious diseases

Mechanistic models aim to mathematically represent the dynamic processes within a system by using known physical, biological or chemical laws. In the context of infectious disease forecasting, mechanistic models are used to explain how and why a disease is spreading [@yeIntegratingArtificialIntelligence2025]. A commonly used mechanistic model is the compartmental model, where the population is split into health compartments and a system of differential equations governs how people move between these compartments [@mckendrickContributionMathematicalTheory]. This model was first introduced as the susceptible-infectious-recovered (SIR) model [@mckendrickContributionMathematicalTheory].

Limitations of mechanistic models include parameter estimation, the requirement for simplifying assumptions and inability to combine multiple data sources [@yeIntegratingArtificialIntelligence2025; @lanShallowDeepEvolution2025; @rackauckasUniversalDifferentialEquations2021].

## 0.2 Integrating behaviour into infectious disease models

During the COVID-19 pandemic, many mechanistic models were developed, but their forecasting success was varied [@hamiltonIncorporatingEndogenousHuman2024]. This pandemic showed how influential social and behavioural factors were in changing the course of outbreaks, emphasising the importance of integrating them into modelling to produce better forecasts that can be used to inform policymakers [@joBehavioralChangeModels2026; @duPandemicFatigueImpedes2022; @pantParadoxNeglectingChanges2025].

Often, behaviour was included exogenously via public health guidance. However, it was identified that an important way to improve forecasting was accounting for the behavioural response endogenously, when the behaviour is represented as a function of another time-dependent variable or state within the model and is able to alter the epidemiological dynamics [@rahmandadEnhancingLongtermForecasting2022].

The coupled behaviour-disease dynamic is complex to model and the mechanisms to represent behavioural change are poorly understood [@johnstonDynamicalFrameworkModeling2020; @ryanBehaviourDiseaseTransmission]. Attempts have been made to establish theory on how to integrate behaviour, such as using behavioural perception feedback variables [@johnstonDynamicalFrameworkModeling2020] and the health belief model [@ryanBehaviourDiseaseTransmission]. However, relationships are often predefined phenomenologically based on mathematical properties and epidemiological assumptions, the variables are hard to calibrate [@johnstonDynamicalFrameworkModeling2020], and we need clearer justifications of how these behavioural assumptions are translated into analytical equations [@joBehavioralChangeModels2026].

Three main approaches exist to incorporate behaviour endogenously: introducing a feedback loop where the transmission-rate depends on a model state; game/utility theory, where individuals decide whether to adopt protective behaviours in response to interventions; and opinion/information spread, where risk perception diffuses through the population [@hamiltonIncorporatingEndogenousHuman2024]. The feedback loop approach is the most straightforward and analyses have shown that a simple compartmental model with a feedback loop can predict COVID-19 deaths as well as the CDC ensemble [@rahmandadEnhancingLongtermForecasting2022], and that a prevalence-dependent transmission-rate reduces forecast error compared with a constant rate [@mendaExplainingCOVID19Outbreaks2021].

Real-world behavioural data, most commonly social contact surveys and mobile phone mobility data, have also been integrated into models to improve forecasting and parameter estimation [@mundayEvaluatingUseSocial2023; @meynentDemographyindependentBehaviouralDynamics2025; @wallingaUsingDataSocial2006; @badrAssociationMobilityPatterns2020; @sulyokCommunityMovementCOVID192020; @tomoriIndividualSocialContact2021; @oliverMobilePhoneData2020; @gimmaChangesSocialContacts2022; @verelstSOCRATESCoMixPlatformTimely2021]. Contact data has been shown to be more informative than mobility data for predictive purposes [@koherEpidemicModellingMonitoring2023; @tomoriIndividualSocialContact2021], though both are subject to such as selection biases such as memory and social desirability, and coverage bias respectively [@meynentDemographyindependentBehaviouralDynamics2025; @hoangSystematicReviewSocial2019].

## 0.3 Hybrid mechanistic-machine learning models

Recent developments in machine learning (ML) methodologies have motivated their use in epidemiology [@kuwaharaPredictingCOVID19Pandemic2023]. Classical ML methods have been used for epidemiological time-series forecasting such as transformers [@komodromosCrossCountryLearningNational2026], gradient-boosted decision tree methods [@komodromosCrossCountryLearningNational2026], and deep learning approaches [@meynentDemographyindependentBehaviouralDynamics2025]. However, purely ML methods have limitations, including lack of interpretability, overfitting, and inability to include established epidemiological theory [@rahimiReviewCOVID19Forecasting2023; @kuwaharaPredictingCOVID19Pandemic2023]. Moreover, they require large training datasets [@rackauckasUniversalDifferentialEquations2021] and large amounts of computational resources [@zhangUniversalDifferentialEquations2025]. In real-time epidemiological contexts, data can be scarce and forecasts need to be produced quickly.

This has motivated the exploration of hybrid mechanistic-ML models, that retain mechanistic structure, but enable the use of multiple data streams and big data to improve the accuracy of its predictions [@yeIntegratingArtificialIntelligence2025]. This hybrid mechanistic-ML approach has been used in systems biology, for example, in blood flow dynamics [@kissasMachineLearningCardiovascular2020] and cancer research [@greeneBiologicallyInformedNeural2020; @lanShallowDeepEvolution2025; @elmarakebyBiologicallyInformedDeep2021].

Attempts to integrate ML into mechanistic epidemiological modelling most commonly take one of two forms [@yeIntegratingArtificialIntelligence2025]. Physics-informed NNs (PINNs) embed the differential equation system as a residual penalty in the loss function, so the ODE is solved implicitly during training. While this enforces mechanistic consistency, it cannot exploit efficient numerical ODE solvers or adjoint techniques, making training computationally expensive [@rackauckasUniversalDifferentialEquations2021; @zhangUniversalDifferentialEquations2025]. AI-augmented epidemiological models instead train an ML component to learn an unknown parameter or process, then pass its output to a numerically solved mechanistic model. This separation allows the ML step to use any standard solver, improving computational efficiency [@yeIntegratingArtificialIntelligence2025].

## 0.4 Universal differential equations

In systems biology, methods to identify the unknown dynamics within biological processes have been developed [@CurrentStateOpena]. Recently, the use of NNs has become popular, for example neural ordinary differential equations (NODEs) where each state is replaced with a NN [@chenNeuralOrdinaryDifferential2019]. However, these methods offer limited interpretability, require large amounts of data, and do not allow the integration of all prior knowledge. In contrast, a partially specified model is one where only some components are represented by unknown functions. They allow prior knowledge to be included, whilst avoiding simplifying assumptions [@woodPartiallySpecifiedEcological2001].

A relatively new AI-augmented approach using partially specified models that embed NNs within the mechanistic structure of a dynamical system are UDEs. Known dynamics of the system can be explicitly included, and the NNs can use observed data to learn and approximate unknown components [@rackauckasUniversalDifferentialEquations2021].

This allows the advantages of ML and mechanistic modelling to be combined and to complement the flaws of one another by learning unknown components of the system in a data-driven, computationally efficient way [@zhangUniversalDifferentialEquations2025], while still being able to incorporate prior epidemiological knowledge and constrain the system. This can prevent overfitting with smaller training datasets [@zhangUniversalDifferentialEquations2025], allow improved identification of nonlinear interactions within the system, allowing the interpretation of the dynamics [@rackauckasUniversalDifferentialEquations2021], and in our context, the assignment of epidemiological meaning to the parameters.

NNs are the preferred approximator within a UDE because they scale efficiently to high-dimensional input spaces, unlike splines [@woodPartiallySpecifiedEcological2001], whose basis function requirements grow exponentially with dimension [@whitehornPenalizedSplinesSmooth2013; @rackauckasUniversalDifferentialEquations2021] or Gaussian processes (GPs) [@zotero-item-1521] which require a predefined covariance structure and also scale to high dimensions poorly [@hsinSymbolicRegressionSparse2024].

UDEs have been applied in a range of areas of systems biology. For example, glucose dynamics [@rooijPhysiologyinformedRegularisationEnables2025], glycolysis [@CurrentStateOpena], STAT5 dimerisation [@CurrentStateOpena; @philippsNonNegativeUniversalDifferential2024], pancreatic c-peptide production [@derooijConditionalUniversalDifferential2025], Lotka-Volterra dynamics [@rackauckasUniversalDifferentialEquations2021], and have been extended to optimal control problems in cancer treatment [@zhangUniversalDifferentialEquations2025].

Their use has also been investigated in the context of infectious disease forecasting. For example, [@schmidWastewaterinformedNeuralCompartmental2026] used NNs to parameterise a time-varying transmission and reporting rate, learning the mapping from noisy wastewater surveillance data to reported case counts to integrate multiple data modalities and make longer horizon predictions. In [@rojas-camposLearningCOVID19Regional2023], the force of infection from neighbouring regions to a target region was approximated to capture the complex dynamics of disease spread between regions and improve predictions. Moreover, [@dandekarMachineLearningAidedGlobal2020a; @dandekarNeuralNetworkAided2020] introduced a quarantine compartment into the SIR model, and then approximated the quarantining rate, giving interpretable information about the effectiveness of quarantine restrictions in a region.

The use of the UDE method for coupled behaviour-disease dynamics has not been extensively researched. The only example at the time of writing is in [@kuwaharaPredictingCOVID19Pandemic2023], where they investigated the link between the population's response during the COVID-19 pandemic, and multiple waves. The timing of interventions made it clear that a large first wave led to strict interventions being implemented, the number of infections decreasing and then restrictions being relaxed, leading to a second wave. They used UDEs to learn the interaction between mobility and infections to predict the future trajectory of cases and mobility patterns by fitting the UDE to mobility and infection prevalence data. They introduced learning biases, that encode social or biological assumptions, such as the transmission-rate being monotonically increasing with mobility.

## 0.5 Symbolic regression

Symbolic regression (SR) is a method of reconstructing models in a symbolic form directly from observed data and recent methods have been developed to automate this process [@cranmerInterpretableMachineLearning2023]. The objective of SR is to balance simplicity and accuracy, by representing the model in the simplest possible way without losing any key information or features. There are two main methods for recovering the symbolic equation from observed data: sparse regression and evolutionary algorithms.

Sparse regression methods such as SINDy [@DiscoveringGoverningEquations] finds the combination of functions, from a predefined candidate library, with the fewest non-zero coefficients that still fit the observed dynamics. However, dynamics can only be represented as a linear combination of the predefined library, so any nonlinear terms must be explicitly included, requiring strong prior knowledge.

The evolutionary algorithm approach is commonly implemented using *SymbolicRegression.jl* [@cranmerInterpretableMachineLearning2023; @cranmerDiscoveringSymbolicModels2020] that takes a simple evolutionary algorithm and introduces some modifications, including age-regularised selection to improve search efficiency. This evolutionary algorithm searches over the space of mathematical expressions, and uses tournament selection to minimise complexity and prediction error. The algorithm outputs a Pareto frontier of potential analytical functions of varying complexity, where no equation is both simpler and more accurate than another [@DiscoveringGoverningEquations].

As the number of input variables and operators increases, the SR search scales exponentially. To counteract this, high-dimensional data can be approximated using a NN then SR can be applied. Research has shown that the SR representation can extrapolate more reliably beyond the range of data seen during training than the NN alone [@cranmerDiscoveringSymbolicModels2020]. Additionally, using a NN approximation means infinitely many input-output data pairs can be generated, addressing data scarcity issues [@ioannouEmpiricalInvestigationNeural2026; @rackauckasUniversalDifferentialEquations2021].

In the UDE setting, SR can be applied to the NN approximation to recover an interpretable analytical representation of the unknown process [@rackauckasUniversalDifferentialEquations2021]. This enhances interpretability and reduces the black box effect of traditional ML techniques. Moreover, it can give us insights into the unknown underlying mechanisms. Undertaking SR on only the unknown part of the differential equation system can generate better results than when applied to the whole system [@rackauckasUniversalDifferentialEquations2021]. In more challenging settings, including chaotic systems and high measurement noise, direct SR may fail entirely, whereas applying SR to the NN approximation within a UDE has succeeded [@ScientificMachineLearning].

SINDy has been applied to a UDE in an epidemiological context by [@rojas-camposLearningCOVID19Regional2023], where the symbolic form of the force of infection from neighbouring regions was recovered. When replacing the NN with the analytical equation, the difference in model performance was negligible compared with the UDE alone.

## 0.6 Research gap and motivation

Despite the promise of hybrid mechanistic-ML models, most methods attempt to enhance epidemiological parts of the model, with limited attention given to socio-behavioural mechanisms, and limited integration of big data [@yeIntegratingArtificialIntelligence2025]. UDEs have been shown to be a promising method of integrating mechanistic understanding with new ML techniques in many application areas, however, their application to behavioural modelling in infectious disease epidemiology is underexplored. To date, only one application exists [@kuwaharaPredictingCOVID19Pandemic2023], and in this setting, the scalability of the NN was not leveraged by incorporating the high-dimensional behavioural data, and the symbolic form of the behavioural response was not recovered.

This PhD investigates using UDEs and SR to recover a symbolic form of the behavioural response to an epidemic, providing both an interpretable characterisation of the response and a mechanistically grounded model that improves epidemiological forecasting.

# Aims and Objectives

The aim of this PhD is to recover an underlying behavioural response to an epidemic from high-dimensional behavioural data, and explore whether this learned behaviour-disease interplay can improve epidemic forecasting. This is investigated using universal differential equations (UDEs) and symbolic regression (SR).

The objectives are as follows:

- **Chapter 1:** Determine under what observational noise and data availability conditions a UDE can recover the underlying behavioural response, and whether SR can recover the correct analytical expression from synthetic epidemic data, to define the boundaries of the UDE+SR method.
- **Chapter 2:** Investigate whether integrating real-time behavioural data into our UDE model can improve our forecasting ability in comparison to a model that estimates a time-varying transmission-rate as a random walk. Investigate the differences between recovered behavioural responses across waves.
- **Chapter 3:** Investigate the transferability of learnt behavioural responses across locations and assess how we can use behavioural data from multiple data-rich contexts to inform forecasting in emerging outbreaks where only limited early time series data are available.

# 1. Chapter 1: Recovering a behavioural response in idealised conditions

## 1.1 Introduction

Chapter 1 investigates if we can learn a behavioural response to an epidemic in idealised conditions. Combining UDEs and SR into one method is a promising approach for integrating epidemiological understanding with NNs to recover analytical forms for underlying processes [@rackauckasUniversalDifferentialEquations2021; @ScientificMachineLearning]. While UDEs have been applied to epidemiological contexts [@schmidWastewaterinformedNeuralCompartmental2026; @rojas-camposLearningCOVID19Regional2023; @dandekarMachineLearningAidedGlobal2020a; @dandekarNeuralNetworkAided2020], their application to learn the coupled behaviour-disease relationship remains largely unexplored. To our knowledge the only study is [@kuwaharaPredictingCOVID19Pandemic2023], and here SR was not applied.

We use synthetic data to systematically explore whether the UDE+SR method can recover the functional form for the behavioural response, investigate the impact of introducing synthetic behavioural data and multiple-datasets. We explore the limitations by emulating real-world situations through the introduction of observational noise and reducing the training datasets. Results show under what conditions this recovery is possible, and motivate and inform further research into using real data to recover a behavioural response.

## 1.2 Methods

### 1.2.1 Phase 1: create ideal conditions for a symbolic UDE method

We use an SEIRD (Susceptible, Exposed, Infectious, Recovered, Deceased) compartmental model with active population $N(t) = S(t) + E(t) + I(t) + R(t)$, governed by:

$$
\begin{aligned}
\frac{dS}{dt} &= -\beta(I(t))\frac{S(t)I(t)}{N(t)}, \\
\frac{dE}{dt} &= \beta(I(t))\frac{S(t)I(t)}{N(t)} - \sigma E(t), \\
\frac{dI}{dt} &= \sigma E(t) - (\gamma+\delta)I(t), \\
\frac{dR}{dt} &= \gamma I(t), \\
\frac{dD}{dt} &= \delta I(t)
\end{aligned}
$$

where $\sigma$ is the inverse of the latent period, $\gamma$ is the recovery rate, and $\delta$ is the disease-induced mortality rate. Endogenous behaviour is incorporated via a time-varying transmission rate $\beta(I(t))$, reflecting adaptive protective behaviours in the population.

We explore three generating functional forms [@pantParadoxNeglectingChanges2025]:

**Exponential form:**

$$
\beta(I(t)) = \beta_0 e^{-\zeta \delta I(t)} \tag{1}
$$

**Rational form:**

$$
\beta(I(t)) = \frac{\beta_0}{1+\zeta \delta I(t)} \tag{2}
$$

**Mixed form:**

$$
\beta(I(t)) = \frac{\beta_0 e^{-\zeta \delta I(t)}}{1+\zeta \delta I(t)} \tag{3}
$$

where $\beta_0$ is the baseline transmission-rate in the absence of behavioural response and $\zeta$ is the strength of the behavioural response. A higher $\zeta$ corresponds to a bigger difference in the population's behaviour when compared with the baseline.

The baseline transmission-rate is given by:

$$
\beta_0 = R_0(\gamma + \delta) \tag{4}
$$

where $R_0$ is the basic reproduction number. When the strength of the behavioural response, $\zeta = 0$, $\beta(I(t)) = \beta_0$, analogous to a model that does not incorporate endogenous behaviour.

: Table 1. Parameters used for data generation of each epidemic trajectory {#tab:parameters-for-data-generation}

| Parameter | Value | Source |
|:---:|:---|:---|
| $\sigma$ | $3\ \text{day}^{-1}$ | [@pantParadoxNeglectingChanges2025; @heTemporalDynamicsViral2020; @lauerIncubationPeriodCoronavirus2020] |
| $\gamma$ | $1/10\ \text{day}^{-1}$ | [@wolfelVirologicalAssessmentHospitalized2020; @puhachSARSCoV2ViralLoad2023] |
| $E(0)$ | $1$ | [@pantParadoxNeglectingChanges2025] |
| $R(0)$, $D(0)$ | $0$ | [@pantParadoxNeglectingChanges2025] |
| $N(0)$ | Varies | [@JHU_csse] |
| $R_0, \pi_0, \delta, \zeta$ | Varies | Estimated using [@pant-github-code] |
| $I(0)$ | $\max\{1.0,\, \pi_0 N(0)\}$ | Derived |
| $S_0$ | $N(0) - E(0) - I(0) - R(0) - D(0)$ | Derived |

We base our synthetic study on the COVID-19 pandemic in 50 US states and the District of Columbia (DC), chosen for the diversity of trajectories and availability of state-level mortality data.

For each of the 51 locations we obtain estimates for varying parameters by independently fitting the model to mortality data, taken from the COVID-19 Data Repository by the Centre for Systems Science and Engineering (CSSE) at John Hopkins University (JHU) [@JHU_csse]. When fitting, we assume the functional form of the time-varying transmission-rate $\beta(I)$ is known [@pant-github-code]. Parameter estimation here is to create empirically grounded inputs for data generation rather than for epidemiological inference. For parameters that remain constant across locations we use fixed parameters based on early SARS-CoV-2 data (Table 1).

For each location, we generated 365 days of data of an epidemic trajectory.

#### Behavioural data

To investigate the introduction of behavioural data, we generate a synthetic contact-rate trajectory $c(t)$ alongside each epidemic trajectory. This represents the behavioural data stream observed alongside the infectious data.

We define $c(t)$ such that $\beta(c(t)) = p \cdot c(t)$ where $p$ is the probability of transmission given a contact, deriving $c(t)$ from Equations 1, 2, and 3:

**Exponential form:**

$$
p=\frac{\beta_{0}}{c_{0}}, \quad c(t) = c_{0}e^{-\zeta \delta I(t)} \tag{5}
$$

**Rational form:**

$$
p=\frac{\beta_{0}}{c_{0}},\quad c(t)= \frac{c_0}{1+\zeta \delta I(t)} \tag{6}
$$

**Mixed form:**

$$
p=\frac{\beta_{0}}{c_{0}},\quad c(t)= \frac{c_0 e^{-\zeta \delta I(t)}}{1+\zeta \delta I(t)} \tag{7}
$$

The baseline contact rate $c_0$ is sampled as

$$
c_{0} \sim \text{Uniform}(8, 20)
$$

spanning the range of mean daily contacts in the pre-pandemic POLYMOD dataset [@mossongSocialContactsMixing2008].

For each state we sample a value of $c_0$ from the uniform distribution above, then generate 365 days of a behavioural data trajectory.

### Universal differential equations (UDEs)

#### Model formulation

In the UDE method, we attempt to learn the "unknown" time-varying transmission-rate by replacing $\beta(I(t))$ with a feed-forward NN $f_{NN}^\theta$ with 2 hidden layers, 5 neurons each, GELU activation functions and a `softplus` final activation function that ensures that $\beta(I(t))\geq 0$ (Figure 1). $\theta$ denotes the trainable parameters of the NN.

![Figure 1. Architecture of the neural network used within the UDE to approximate $\beta(t)$. The input is normalised infectious prevalence $I(t)/N(0)$; two hidden layers with GELU activations learn non-linear transformations; a softplus output activation enforces $\beta(t) \geq 0$.](nn_diagram.png){#fig:nn-diagram width=100%}

We explore three variants of the UDE method.

##### Single-dataset model

This model is trained on a single-dataset, and takes the infectious population normalised by the initial population (the prevalence) as an input:

$$
\mathbf{X}(t) = [I(t)/N(0)]
$$

We use a scaled mean-squared error (MSE) term and a regularisation term as the loss function to minimise.

The scaled MSE is evaluated between the predicted infectious count $\hat{I}(\theta)(t)$ and the observed infectious count $I(t)$ and is given by:

$$
\mathrm{L}^I_{MSE}(\theta) = \frac{1}{T} \sum_{t=1}^T \left(\frac{ \hat{I}(\theta)_t - I_t }{I_{\text{max}}-I_{\text{min}}}\right)^2
$$

The regularisation term is to prevent the NN from overfitting, and we use an $L2$ regularisation term given by:

$$
\mathrm{L}_{\text{reg}}(\theta)=\lambda \lVert \theta \rVert_{2}^2,\quad\lambda=10^{-6}
$$

We minimise the sum of both loss terms to find $\theta^*$ such that:

$$
\theta^* = \arg\min_{\theta}\left[\mathrm{L}^I_{MSE}(\theta) + \mathrm{L}_{reg}(\theta)\right]
$$

##### Multiple-dataset model

A single NN is shared across all states $j$, with state-specific $\beta_{0,j}$. The transmission-rate is given by:

$$
\beta_j(t) = \beta_{0,j} \, f_{\mathrm{NN}}^{\theta}(I_j(t)/N_j(0)),
$$

The shared weights $\theta$ learn a universal prevalence-behaviour response, while $\beta_{0,j}$ scales this function per state. Training simultaneously estimates $\theta$ and all $\beta_{0,j}$.

In the multiple-dataset setting, we evaluate a combined loss and gradient across multiple-datasets, using this to update $\theta$:

$$
\theta^* = \arg\min_{\theta} \left[\mathrm{L}_{\text{reg}}(\theta) + \sum_{j=1}^{M}\mathrm{L}_{\text{MSE},j}^{I}(\theta)\right]
$$

where $M$ is the number of datasets.

##### Behavioural data model

We first assume the functional form $c(t)$ is known, the NN takes $c(t)$ as input and approximates $\beta(t) = p \cdot c(t)$. Then, we relax this assumption, introducing $c(t)$ as an additional state variable in the ODE system and approximate its dynamics with a second neural network, $g^\phi_\text{NN}$, taking the normalised infectious prevalence and the normalised contact rate as inputs:

$$
\frac{dc}{dt} = g^\phi_\text{NN}(I(t)/N(0), c(t)^\text{norm})
$$

The two networks are trained jointly; $f^\theta_\text{NN}$ learns how transmission depends on contacts, while $g^\phi_\text{NN}$ learns how contact rates respond to prevalence.

An additional loss term evaluating the loss between observed and predicted contacts is included:

$$
\theta^* = \arg\min_{\theta}\left[\mathrm{L}_{\text{MSE}}^{I}(\theta) + \mathrm{L}_{\text{MSE}}^{c}(\theta) + \mathrm{L}_{\text{reg}}(\theta)\right]
$$

where,

$$
\mathrm{L}_{\text{MSE}}^{c}(\theta) = \frac{1}{T} \sum_{t=1}^{T} \left(\frac{\hat{c}_t - c_t}{c_{\text{max}} - c_{\text{min}}}\right)^2
$$

#### UDE training

We train the UDE using two optimisers; Adam [@kingmaAdamMethodStochastic2017] optimiser for initial parameter updates followed by LBFGS [@zotero-item-1591] for refinement, using automatic differentiation to compute the gradient of the loss with respect to the NN parameters then updating the NN weights.

#### Train / validation split

To prevent the NN overfitting we can use train/validation split. We choose the NN parameters at the point where the validation loss has its global minimum. We split our data into 80% training and 20% validation.

#### Multistart

The continuous ranked probability score (CRPS) is a proper scoring rule that generalises the MSE to probabilistic forecasts, rewarding both calibration and sharpness [@gneitingStrictlyProperScoring2007]. It can be applied to log-transformed data [@bosseScoringEpidemiologicalForecasts2023] to avoid peak-dominated comparisons across trajectories and prevalence values.

Multistart is a method to remove initialisations that do not converge during training, often due to the optimiser getting stuck in a local minimum [@CurrentStateOpena]. We randomise initialisations and rank them by their validation loss, retaining the best-performing fraction at a given multistart threshold. We evaluate the CRPS of the full retained ensemble on the training data, increasing the multistart threshold until the CRPS worsens, then using the last threshold before that happened.

We also remove initialisations that result in predictions of infectious individuals that exceed the population size over a 3 year forecast.

### Symbolic regression

After training the NN to approximate the transmission-rate, we attempt to recover the true functional form used in data generation using SR.

Since the NN output is an approximator that can be evaluated at any input, we can generate many input-output pairs, overcoming the data scarcity limitation in traditional SR applications [@rackauckasUniversalDifferentialEquations2021].

We generate 1,000 input/output pairs, by evaluating the NN at $1,000$ uniformly distributed points between $[0,1]$ and apply the *SymbolicRegression.jl* algorithm.

### Validation

#### Baseline model

We compare our models to a baseline model, constructed by fitting an SEIRD model with the same epidemiological parameters and initial conditions as the UDE, estimating the single constant scalar transmission-rate with the same two-stage optimiser. We evaluate uncertainty using a Laplace/delta-method approximation at the fitted optimum: the standard nonlinear least-squares delta method for noise-free data, and the inverse Hessian of the negative binomial log-likelihood for noisy data.

To compare against the UDE ensemble, we draw $N_\text{draws}$ samples from a normal distribution with mean equal to the optimised scalar $\hat{\beta}_0$ and standard deviation equal to the estimated standard error, where $N_\text{draws}$ is equal to the number of seeds retained after multistart for the UDE. Then we propagate each through the ODE, and compute CRPS from the resulting baseline trajectory ensemble in the same way as for the UDE. We report the ratio of these two CRPS values:

$$
rCRPS = \frac{CRPS_{\text{UDE}}}{CRPS_{\text{baseline}}}
$$

with $rCRPS < 1$ indicating the UDE outperforms the baseline.

#### Single-dataset and behavioural dataset setting

We run $100$ initialisations of each experiment across all 51 locations and three functional forms. We report the scaled MSE and CRPS of the UDE ensemble.

We apply SR to each trained UDE, and replace the transmission-rate with the recovered SR result in the ODE system. We refer to this model as the SEIRD+SR model. We also compare the recovered symbolic forms to the ground truth.

#### Multiple-dataset setting

Datasets are added incrementally in order of increasing MSE to the target trajectory, so training begins with the most similar outbreak and progressively incorporates more diverse ones. We then run 100 initialisations in these ideal data conditions and report the same metrics.

### 1.2.2 Phase 2: Explore limitations of the UDE method

In Phase 2, we systematically degrade the data quality and structure to investigate UDE performance, emulating real-world conditions. We test whether introducing behavioural data or multiple-datasets can restore performance.

#### Observational noise

We assume that the infectious compartment $I(t)$ is directly observed, subject to observational noise. To simulate realistic noise in the observations, which are typically overdispersed, we generate noisy observations by drawing from a negative binomial distribution [@lloyd-smithMaximumLikelihoodEstimation2007; @EstimatingTimevaryingReproduction; @daviesEstimatedTransmissibilityImpact2021a]. We train the UDE on these noisy observations, replacing the scaled MSE loss with a negative binomial log-likelihood. To separate the contribution of the loss function change from the contribution of the noise itself, we additionally train the UDE on the same noisy observations using the scaled MSE loss.

A limitation of our method is that we do not model systematic observation bias.

#### Limited data

We reduce the amount of observed datapoints given to the NN during training. We validate performance in two ways; recovery of the transmission-rate and performance on unseen data.

#### Introducing multiple-datasets and behavioural data

We then use the multiple-dataset and behavioural data settings to see if we can recover UDE performance.

## 1.3 Results

### 1.3.1 Ideal conditions

Under noise-free, complete-data conditions, the UDE consistently approximated the in-sample transmission-rate across all three functional forms and 51 US states, though out-of-sample performance was more variable, with some initialisations performing poorly at prevalence values outside the training range (Figure 2; full results in Appendix H.1). Of the 153 simulations run, the baseline only outperformed the UDE model 9 times (Table 2).

![Figure 2. UDE performance for five US states under the exponential $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline.](present_results_panel_custom_locations_beta_exp.png){#fig:results-exp width=100%}

Performance was best for the exponential and mixed forms, with the rational form producing rCRPS values roughly twice as large (Table 2, Figure 3). Relative performance of the UDE against the baseline on out-of-sample transmission-rate recovery was much smaller.

: Table 2. Geometric mean of the rCRPS results for different transmission-rate functional forms across all 51 locations; UDE wins reports when rCRPS < 1. {#tab:rcrps}

| Beta function | Infectious trajectory: rCRPS | Infectious trajectory: UDE wins | $\beta(I)$ in-sample: rCRPS | $\beta(I)$ in-sample: UDE wins | $\beta(I)$ out-of-sample: rCRPS | $\beta(I)$ out-of-sample: UDE wins |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Exponential | 0.00955 | 50 (98.0%) | 0.0212 | 50 (98.0%) | 0.0205 | 50 (98.0%) |
| Rational | 0.0221 | 50 (98.0%) | 0.0500 | 49 (96.1%) | 0.0974 | 50 (98.0%) |
| Mixed | 0.0101 | 50 (98.0%) | 0.0276 | 50 (98.0%) | 0.0283 | 51 (100.0%) |

![Figure 3. Distribution of rCRPS across all 51 US states for each transmission-rate functional form. Values below rCRPS = 1 indicate UDE outperforms the baseline. Infectious trajectory scored on the log scale (left), in-sample $\beta$ recovery (middle), and out-of-sample $\beta$ recovery (right).](rcrps_violin.png){#fig:results-violin width=100%}

In nearly all cases (except for 1), the UDE consistently recovers the correct magnitude and timing of the peak, with more variation in the recovery of the timing, see Figure 4.

![Figure 4. Recovered versus true epidemic peak day (left) and peak magnitude (right) across all 51 states and three functional forms. Dashed diagonal = perfect recovery. Coloured circles = UDE by functional form; grey crosses = baseline.](peak_recovery_scatter.png){#fig:results-peak-recovery width=100%}

We also considered the geometric mean of the relative performance of the UDE in comparison to the baseline, at each prevalence value (Figure 5). We see relative decreases in performance of the UDE when the constant transmission-rate estimated by the baseline models typically equals the ground truth value. This is expected, as there will be a point during the epidemic where the constant transmission-rate is the true transmission-rate. Then out-of-sample, the relative performance of the UDE model gradually decreases.

![Figure 5. Pointwise geometric mean rCRPS for log-transformed $\beta(I/N)$ across 51 states, plotted against normalised prevalence. Left: full range; right: zoomed. Dashed lines mark the in-sample prevalence range (grey) and median baseline-equals-truth crossing (by functional form).](pointwise_beta_rcrps.png){#fig:pointwise-beta-vs-prevalence width=100%}

### 1.3.2 Symbolic Regression

When replacing the NN with the equation output by the SR algorithm, the SEIRD+SR model performs very similarly to the pure UDE model and substantially outperforms the baseline (Figure 6, Table 3). Across 48 locations, the SEIRD+SR model outperforms the baseline in 47 cases (97.9%) for infectious trajectory and in-sample and out-of-sample $\beta$ recovery. However, compared directly to the UDE, SR wins in only 32 locations (66.7%) for the infectious trajectory, indicating a small but consistent performance cost from substituting the NN with a fixed analytical form.

However, when we examine the symbolic forms that are selected by the algorithm we see that the true form is not often selected (Figure 7). Within the bounds of observed prevalence, the function is degenerate and will have many analytical forms that produce very similar curves. Note that only 48 locations are included in the SR analysis, due to failed runs that need to be rerun.

![Figure 6. Distribution of rCRPS across all 51 US states for the SEIRD+SR model vs the UDE model for the exponential functional form. Values below rCRPS = 1 indicate the model outperforms the baseline. Infectious trajectory (left), in-sample $\beta$ recovery (middle), and out-of-sample $\beta$ recovery (right).](sr_ude_baseline_rcrps_violin_exp.png){#fig:sr-ude-baseline-rcrps-violin-exp width=100%}

![Figure 7. Number of equations of each complexity selected by *SymbolicRegression.jl* algorithm. The ground truth functional form is complexity 8.](sr_equation_complexity_histogram.png){#fig:complexity-hist width=100%}

: Table 3. Geometric mean of the rCRPS for the SEIRD+SR model compared to the baseline and the UDE across 48 locations. SR wins when rCRPS < 1. {#tab:sr_results}

| Comparison | Infectious trajectory: rCRPS | Infectious trajectory: SR wins | $\beta(I)$ in-sample: rCRPS | $\beta(I)$ in-sample: SR wins | $\beta(I)$ out-of-sample: rCRPS | $\beta(I)$ out-of-sample: SR wins |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| vs Baseline | 0.00898 | 47 (97.9%) | 0.01955 | 47 (97.9%) | 0.02063 | 47 (97.9%) |
| vs UDE | 0.902 | 32 (66.7%) | 0.949 | 32 (66.7%) | 0.921 | 42 (87.5%) |

### 1.3.3 Testing limitations

These results are preliminary, run on a single dataset, and must be verified across other datasets.

Under noisy conditions, the UDE still recovers the time-varying transmission-rate, though performance degrades and as noise level increases and we get increased out-of-sample variance. Despite this, the UDE still consistently outperforms the baseline.

With reduced training data, recovery and prediction improves significantly beyond a threshold of around 42 days. Prior to this point, comparably or worse than the baseline. Past this point, the UDE progressively recovers the true functional form. Around the peak, the UDE can predict peak timing and magnitude approximately one week in advance, with magnitude prediction outperforming the baseline.

Full results are in Appendix H.

## 1.4 Discussion

This chapter investigated whether a UDE framework could learn and recover a prevalence-dependent transmission-rate under conditions of varying data quality. Under idealised conditions, the UDE substantially outperformed a constant-transmission-rate baseline across all three functional forms tested, winning 150 of 153 comparisons for the infectious trajectory and correctly recovering peak timing and magnitude in nearly all cases. Out-of-sample, performance degraded and variance across initialisations was considerably higher than in-sample.

The SR results highlight the promise and limitations of this approach. The performance of the SEIRD+SR model is very similar to the UDE alone, showing that it doesn't degrade performance, and in fact in many cases provides a better approximation of the ground truth, however, recovery of the ground truth functional form was not successful. Given that many analytical forms can be used to approximate functions in a limited domain, and these approximations are equivalent in their error evaluation, SR is still considered a promising method to explore. Further investigation into adjusting the algorithm settings will be investigated.

The initial results regarding smaller training datasets and noisy observations are promising for recovering the underlying relationship between transmission and behaviour. However, they also highlight that this approach may offer the least benefit early in an outbreak, when data are scarce. Phase 2 will investigate whether introducing multiple-datasets or behavioural data streams can enable better performance at earlier outbreak stages.

The main limitations of this work are that it is undertaken on synthetic data. While we attempt to emulate real outbreaks by decreasing data quality and quantity during training, these conditions are only tested orthogonally, which is not representative of real data, and we do not introduce bias. Additionally, we consider only endogenous behaviour; in reality, behaviour also changes in response to external factors such as policy changes or media coverage. In Chapter 2, we address these limitations by testing the UDE method on real data and including an exogenous signal as an input into the neural network.

A further limitation is that we assume behaviour responds to prevalence and is homogeneous, without distinguishing explicit behavioural decision-making. Future work could explore whether behaviour responds to other observed data streams such as hospitalisations, mortality, or incidence.

# 2. Chapter 2: Integrating behavioural data into a UDE to improve epidemiological forecasts

## 2.1 Introduction

Chapter 2 moves beyond the synthetic environment of Chapter 1 to investigate whether real behavioural data can improve epidemic forecasts. Without ground-truth transmission-rates, validation relies entirely on predictive performance.

To our knowledge, only one study has integrated behavioural data, specifically Google mobility data [@COVID19CommunityMobility], into a UDE for epidemiological forecasting [@kuwaharaPredictingCOVID19Pandemic2023]. However, contact survey data has been shown to provide more forecasting value [@koherEpidemicModellingMonitoring2023], and better reflects infection dynamics [@tomoriIndividualSocialContact2021] than mobility data alone. Epidemiological models tend to struggle with predicting turning points and second waves. Incorporating behavioural delays can enrich model dynamics and enable second-wave prediction [@kuwaharaPredictingCOVID19Pandemic2023], but delay parameters are typically hard to identify empirically [@joBehavioralChangeModels2026]. Additionally, research has shown that protective behaviours decreased over multiple waves indicating the existence of pandemic fatigue [@duPandemicFatigueImpedes2022].

We address these gaps by using multiple behavioural data streams collected in COVID-19 in the UK [@gimmaChangesSocialContacts2022], alongside an exogenous policy signal, extending Chapter 1's endogenous only framework. We introduce a risk-perception lag explicitly, and compare behavioural responses across two epidemic periods to assess how transferable the learned dynamics are.

Results will determine the forecasting ability of the UDE method using real-world behavioural data, comparing it to a baseline with no behavioural data input.

## 2.2 Methods

### 2.2.1 Data

We will fit our model to ONS daily infection incidence data [@inc2prevgithub; @abbottEstimatingEpidemiologicalQuantities2022]. Compared with case counts, this removes the effects of reporting delays and testing rates.

We will obtain our behavioural data from three sources:

- **CoMix** [@gimmaChangesSocialContacts2022] is a large-scale, repeating, longitudinal survey, run weekly from March 2020 to March 2022 in 20 European countries. We use the UK dataset which is the most complete.
- **ONS Opinions and Lifestyle survey (OPN)** [@CoronavirusSocialImpacts] collected weekly data on work, behaviour and compliance for adults in Great Britain. Great Britain makes up approximately 97% of the UK's population [@EstimatesPopulationUK], so we will use it as a proxy.
- **Google Community Mobility Report** [@COVID19CommunityMobility] provides a percentage change in mobility from a pre-pandemic baseline, stratified by destination category. We use the location categories that showed strong negative correlations with COVID-19 case incidence [@sulyokCommunityMovementCOVID192020].

### Exogenous factors

For exogenous policy stringency we use the Oxford COVID-19 Government Response Tracker (OxCGRT) [@haleGlobalPanelDatabase2021] which contains a daily quantitative representation of policies implemented during the COVID-19 pandemic and a policy stringency index.

Details of the data streams we will extract can be found in Appendix A.

### 2.2.2 Model

We will use the UDE method described in Chapter 1, but introduce our behavioural data streams as observation models for latent state variables, with each latent state mapping to multiple observed data streams.

We will model two latent states:

- $c_1(t)$: social mixing
- $c_2(t)$: protective measures

We assume that the latent states are related to the observations through a linear equation [@kenettIntegratedAnalysisBehavioural2022; @chavanceLatentVariablesStructural2010], so the observational models are defined as follows $h_j(c_i(t)) = \alpha_j \cdot c_i(t) + \beta_j$, where $\alpha_j$ and $\beta_j$ represent parameters that are estimated jointly with the NN during the gradient-based optimisation.

The dynamics of each latent state will be learned by a separate NN. During training, the latent state will be mapped to the behavioural data streams via the respective observational models $h_j$, and the respective losses will be calculated against the observed values. The NN's training objective will be to minimise these losses combined with the incidence loss and regularisation.

For each latent state, we define a reference observation, where $h_j(c_i(t))=c_i(t)$. For social mixing, we use the mean contacts, and for protective measures we use the proportion of the population wearing a face mask.

We will also introduce an exogenous variable $ex(t)$, representing policy stringency, taken directly from the OxCGRT weighted stringency index during the training window, and held constant at its last observed value over the forecast horizon.

We will introduce a delay describing the risk perception lag; the delay between infections changing and people changing their behaviour, via another state variable $M(t)$. This is to reflect that when the population's behaviour changes it will reflect their perception of the current epidemic situation, and not the current infection levels.

Our UDE system is as follows:

$$
\begin{aligned}
\frac{dS}{dt} &= -f_{NN}^\theta(c_{1}(t),c_{2}(t)) \frac{S(t)I(t)}{N(t)}, \\
\frac{dE}{dt} &= f_{NN}^\theta(c_{1}(t),c_{2}(t))\frac{S(t)I(t)}{N(t)} - \sigma E(t), \\
\frac{dI}{dt} &= \sigma E(t) - (\gamma+\delta)I(t), \\
\frac{dR}{dt} &= \gamma I(t), \\
\frac{dD}{dt} &= \delta I(t), \\
\frac{dM}{dt} &= \frac{1}{\tau}(I(t)-M(t)), \\
\frac{dc_{i}}{dt} &= g_{NN_i}^\phi(M(t), \Delta I(t), c_{i}(t), R(t), ex(t))
\end{aligned} \tag{8}
$$

where $f_{NN}^\theta$ is a NN that depends on the population's behaviour and $g_{NN}^\phi$ is a NN that depends on perception of prevalence, incidence, current behaviour, number of people recovered, and the current policy stringency. So $f_{NN}^\theta$ describes how transmission changes in response to people's behaviour, and $g_{NN}^\phi$ describes how behaviour changes in response to the epidemic situation.

We will take $\sigma = 1/3$ day$^{-1}$ [@heTemporalDynamicsViral2020; @lauerIncubationPeriodCoronavirus2020] and $\gamma = 1/10$ day$^{-1}$ [@puhachSARSCoV2ViralLoad2023; @wolfelVirologicalAssessmentHospitalized2020] from early COVID-19 literature. We will estimate $\tau$ and $\delta$ as free scalar parameters, jointly optimising them with the NN parameters using gradient-based optimisation.

As one of our motivations is to predict turning points in the correct places, we will use our model to make predictions using an expanding window, initialising with 7 days of training data, and taking steps sizes of 7 days. At each step, the UDE is retrained using warm-start initialisation, where the NN parameters are initialised at the values learned in the previous training window rather than at random, before optimising on the expanded dataset. We will make 1, 2, 3, and 4 week horizon forecasts at each step. Due to disruptions in the CoMix data and the emergence of the Omicron variant, we will conduct analysis on 57 dates between October 2020 and November 2021, as in [@mundayEvaluatingUseSocial2023].

### 2.2.3 Validation

### Predictive power

As we are using real data we do not have a ground truth; we therefore validate our model on predictive abilities across different forecast horizons. We will calculate the CRPS and score the overall performance of each forecast horizon, but also evaluate forecasting performance across 5 phases of different restriction stringencies (Table 4), to evaluate how performance changes over the course of the pandemic, and to highlight if and when during an epidemic a UDE model would provide the most value [@mundayEvaluatingUseSocial2023; @duIncorporatingVariantFrequencies2023].

: Table 4. Restriction phases used to evaluate period-specific forecasting performance. {#tab:phases}

| **Period** | **Start date** | **End date** |
|:---|:---|:---|
| Lockdown 2 | 05/11/20 | 02/12/20 |
| Lockdown 2 easing | 03/12/20 | 19/12/20 |
| Christmas + Lockdown 3 | 20/12/20 | 08/03/21 |
| Lockdown 3 schools open + easing | 09/03/21 | 30/09/21 |
| Opening up | 01/10/21 | 24/11/21 |

### Baseline model

We will compare our model to a baseline SEIRD model that takes a log-random-walk transmission-rate; a standard approach in real-time epidemic forecasting [@funkRealtimeForecastingInfectious2018]:

$$
\log \beta(t) = \log \beta(t-1) + \xi \epsilon(t) \tag{9}
$$

where $\xi$ is the volatility of the transmission-rate and $\epsilon(t) \sim \mathcal{N}(0,1)$. We estimate $\delta$, $\xi$, and $\beta(t)$ using particle Markov chain Monte Carlo (pMCMC) [@andrieuParticleMarkovChain2010]. We will additionally compare against a model where the NNs are replaced with splines, to compare universal approximators within this partially specified model framework.

### 2.2.4 Cross-wave

To assess how the behavioural response changes over time, we train separate UDEs on two UK waves; July 2020–May 2021 and May 2021–November 2021, then compare the recovered transmission-rates and SR symbolic forms. We assess whether the equation structures are consistent across waves, and compare (1) the SR form from one period re-optimised to fit the other, (2) a UDE warm-started from one period and adapted to the next, (3) a UDE trained from scratch on the new period and (4) the baseline.

## 2.3 Discussion

This analysis will give us insights into whether UDEs are a good method of integrating behaviour into epidemiological modelling. Comparison to a baseline will tell us whether using NNs to ingest high-dimensional behaviour data produces better predictions than a model that does not explicitly include behavioural data, and whether we can better predict the timing of turning points, multiple waves, and overall epidemic trajectory magnitude.

Limitations are that we only apply this method in one location where we know there were multiple waves. Validating on a dataset without a second wave would ensure that we are not training our model to always predict multiple waves. Additionally, we only have behavioural data for a period of substantial mandated behavioural change. Although partially captured by the exogenous factor, it is hard to disentangle voluntary behaviour change from policy introductions.

All data sources are aggregated across demographics, future work could introduce more granular data streams, treating each demographic as one state variable.

# 3. Chapter 3: Transferring learned behavioural responses across locations

## 3.1 Introduction

Lack of understanding of behavioural mechanisms is preventing us from making better forecasts despite having abundant behavioural data. When doing real-time analysis of emerging outbreaks, often data is very limited. Chapter 3 looks at whether it is possible to use historical data, such as the large amounts of data collected in the CoMix survey [@gimmaChangesSocialContacts2022], to learn a behavioural response that can be transferred to a different context.

Two distinct types of context shift are relevant to transferability of learned behavioural responses. A temporal context shift is when a model trained on data from one time period is used to forecast a later periods; Chapter 2 investigates this via cross-wave comparisons within the UK. A spatial context shift is when a model trained on data from one location is used to make forecasts in a different location, using similarities in behavioural mechanisms across populations. Studies have shown that pooling epidemic trajectory data across countries can reduce overfitting and improve ML model generalisation [@komodromosCrossCountryLearningNational2026], and that training a neural network on behavioural survey data in a spatial leave-one-out setting can improve short-term case forecasts [@meynentDemographyindependentBehaviouralDynamics2025]. However, the spatial transfer of learned mechanistic behavioural responses across countries has not been extensively explored.

Unlike purely data-driven approaches, our UDE+SR method allows us to incorporate our established epidemiological knowledge to generate a library of potential functional forms for the behavioural response using multiple contexts and test these in other contexts with less data availability. The CoMix survey [@gimmaChangesSocialContacts2022] was undertaken in 20 European countries, with a similar study being undertaken in Germany [@tomoriIndividualSocialContact2021], giving us the opportunity to access similar behavioural data in multiple different locations.

## 3.2 Methods

### 3.2.1 Data

### Behavioural data

We will use the CoMix survey results from the other countries that participated. CoMix was undertaken in 20 countries over different periods [@wongSocialContactPatterns2023; @verelstSOCRATESCoMixPlatformTimely2021], with Germany also carrying out a similar survey, COVIMOD [@tomoriIndividualSocialContact2021]. There is data available for the following countries and time periods [@wongSocialContactPatterns2023].

![Figure 8. Timeline of CoMix and COVIMOD social contact survey data collection by country, spanning January 2020 to January 2023. Each bar represents the data collection period per country.](comix_timeline.png){#fig:comix-timeline width=100%}

### Case data

Since incidence data is not available for all the countries listed above, we will use daily case data taken from the European Centre for Disease Prevention and Control (ECDC) for EU/EEA countries [@DataDailyNumber2022], the UK Health and Security Agency (UKHSA) data dashboard for the UK [@UKHSADataDashboard], and the Federal Office of Public Health (FOPH) for Switzerland [@COVID19SwitzerlandCoronavirus]. This data does not account for reporting delay or underreporting, so we will apply estimates from the literature.

### Exogenous factors

The OxCGRT dataset [@haleGlobalPanelDatabase2021] contains data for 185 countries, including all the countries who undertook the CoMix survey or similar.

### 3.2.2 Cross-location

We will test this spatial context shift by using the same UDE model as in Chapter 2, with two NNs; one learning the relationship between transmission and behaviour change, and the other learning how behaviour changes in response to the epidemic situation.

**Setting 1 (single-dataset transfer):** The UK CoMix dataset was the largest and most complete branch of the survey [@mundayEvaluatingUseSocial2023], so we will train our UDE on this data, in the same way as in Chapter 2, and apply the learned parameters for our two NNs within a UDE model to forecast infections in Belgium and Germany. This tests whether a behavioural response function learned in a single data-rich country generalises to other European contexts, and establishes a baseline for cross-location transferability.

**Setting 2 (multiple-datasets leave-one-out transfer):** We train a single UDE with shared neural network parameters across multiple countries simultaneously, as in the multiple-dataset setting in Chapter 1. We use a leave-one-out setting, selecting a target country that is not used during the UDE training. We will vary the target country, as research has shown that performance of ML models varies across locations [@duIncorporatingVariantFrequencies2023]. This tests whether pooling behavioural data across multiple countries produces a more generalisable behavioural response than single-country training.

**Setting 3 (real-world constrained multiple-datasets transfer):** Setting 2 assumes the full time series of neighbouring countries' data is available at training time, which would not hold in a real-world emerging outbreak. In Setting 3, we repeat the leave-one-out procedure but impose a chronological constraint: for each forecast date $t$, training data from other countries is restricted to observations collected before $t$. This setting tests the approach's forecasting ability in real-world conditions.

### 3.2.3 Validation

To validate we will compare performance of the models outlined in the cross-wave section in Chapter 2.

## 3.3 Discussion

Understanding how to leverage the large amounts of data available could be a valuable contribution to real-time outbreak analysis. If we are able to use data in one location to improve forecasting in a different location with less available data, this could produce accurate forecasts sooner in an epidemic when policy introductions can have the most impact.

This work has several limitations. Firstly, we use daily case data as our incidence measure, which is subject to variation in testing rates and reporting delays across countries. This contrasts with the incidence used in Chapter 2, and could impact the NN's ability to learn the behavioural response due to the noisiness of the signal.

Another limitation is that although we integrate NPIs via our exogenous signal using the OxCGRT, the response or adherence to these restrictions will vary across locations and cultures, which is not included in our analysis. Incorporating attitudes to government interventions from survey data would better account for this.

This work is limited to COVID-19 data, and we have not investigated how the behavioural response would generalise to a novel pathogen. Future work could investigate whether learned responses generalise to other respiratory pathogens or non-European settings, depending on data availability.

# Appendix

## A. Chapter 2 and 3 data streams {#behavioural-data-table}

The data streams used in Chapters 2 and 3 are outlined in the table below. We also specify which latent variable each data stream is an observational model for, and how we will process the data.

: Table 5. Data streams used in the UDE behavioural model, grouped by latent state. CoMix and ONS data are weekly; OxCGRT data are daily and aggregated to weekly for model fitting. All variables are normalised to $[0,1]$ by training range prior to model fitting. {#tab:data_streams}

| **Data source** | **Variable** | **Latent state** | **Processing** |
|:---|:---|:---|:---|
| CoMix | Mean number of contacts | Social mixing | 2-week moving window; weighted mean by age and gender [@EstimatesPopulationUK]; censored at 50 [@gimmaChangesSocialContacts2022]; weekly |
| CoMix | Length of time on public transport | Social mixing | Duration measure; weekly |
| CoMix | Proportion going into work | Social mixing | Proportion directly; weekly |
| CoMix | Proportion wearing face covering | Protective measures | Proportion directly; weekly |
| CoMix | Reported handwashing/sanitiser use | Protective measures | Proportion directly; weekly |
| ONS | Proportion only working from home | Social mixing | Weekly proportion |
| ONS | Proportion staying at home or only leaving for essentials | Social mixing | Weekly proportion |
| ONS | Proportion meeting in personal places | Social mixing | Weekly proportion |
| ONS | Proportion meeting in public places | Social mixing | Weekly proportion |
| ONS | Proportion wearing face covering | Protective measures | Weekly proportion |
| ONS | Proportion complying with handwashing measures | Protective measures | Weekly proportion |
| ONS | Proportion complying with social distancing | Protective measures | Weekly proportion |
| Google Mobility | Retail and recreation | Social mixing | 7-day mean of % change from pre-pandemic baseline; weekly |
| Google Mobility | Grocery and pharmacy | Social mixing | 7-day mean of % change from pre-pandemic baseline; weekly |
| Google Mobility | Transit stations | Social mixing | 7-day mean of % change from pre-pandemic baseline; weekly |
| Google Mobility | Workplaces | Social mixing | 7-day mean of % change from pre-pandemic baseline; weekly |
| OxCGRT | C1 School closing | Exogenous factor | Weighted average of vaccinated and non-vaccinated indicators; $-0.5$ if flag $\neq 1$; daily |
| OxCGRT | C2 Workplace closing | Exogenous factor | Weighted average of vaccinated and non-vaccinated indicators; $-0.5$ if flag $\neq 1$; daily |
| OxCGRT | C3 Cancel public events | Exogenous factor | Weighted average of vaccinated and non-vaccinated indicators; $-0.5$ if flag $\neq 1$; daily |
| OxCGRT | C4 Restrictions on gathering size | Exogenous factor | Weighted average of vaccinated and non-vaccinated indicators; $-0.5$ if flag $\neq 1$; daily |
| OxCGRT | C5 Close public transport | Exogenous factor | Weighted average of vaccinated and non-vaccinated indicators; $-0.5$ if flag $\neq 1$; daily |
| OxCGRT | C6 Stay at home requirements | Exogenous factor | Weighted average of vaccinated and non-vaccinated indicators; $-0.5$ if flag $\neq 1$; daily |
| OxCGRT | C7 Restrictions on internal movement | Exogenous factor | Weighted average of vaccinated and non-vaccinated indicators; $-0.5$ if flag $\neq 1$; daily |
| OxCGRT | C8 Restrictions on international travel | Exogenous factor | Weighted average of vaccinated and non-vaccinated indicators; $-0.5$ if flag $\neq 1$; daily |
| OxCGRT | H1 Public information campaign | Exogenous factor | Weighted average of vaccinated and non-vaccinated indicators; $-0.5$ if flag $\neq 1$; daily |
| OxCGRT | Weighted stringency index | Exogenous factor | Weighted average of vaccinated and non-vaccinated indices; daily |

## B. Acknowledgment of AI usage

I used Claude and Claude Code to help with debugging code, submission to the HPC, and plotting. For writing, I used Claude to do the count words and assist with reducing them by making the language more precise. All writing has been proofread by the author.

## C. Timetable of research

[Timetable of research (PDF)](timetable.pdf)

## D. Confirmation of funding

[Confirmation of funding (PDF)](funding.pdf)

## E. Ethics approval

[Ethics approval (PDF)](ethics_approval.pdf)

## F. Ethics training

[Research ethics online training certificate (PDF)](Research_Ethics_online_training_certificate.pdf)

## G. Data management plan

[Data management plan template (PDF)](CH_LSHTM-Student-DMP-Template.pdf)

[Data management plan (PDF)](dmp.pdf)

## H. Chapter 1: supplementary figures

### H.1 UDE training in ideal conditions {#appendix-results}

![UDE performance for 9 US states under the exponential $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline. (Part 1)](present_results_panel_all_locations_page1_beta_exp.png){#fig:results-exp-all-p1 width=100%}

![UDE performance for 14 US states under the exponential $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline. (Part 2)](present_results_panel_all_locations_page2_beta_exp.png){#fig:results-exp-all-p2 width=100%}

![UDE performance for 14 US states under the exponential $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline. (Part 3)](present_results_panel_all_locations_page3_beta_exp.png){#fig:results-exp-all-p3 width=100%}

![UDE performance for 14 US states under the exponential $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline. (Part 4)](present_results_panel_all_locations_page4_beta_exp.png){#fig:results-exp-all-p4 width=100%}

![UDE performance for 9 US states under the rational $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline. (Part 1)](present_results_panel_all_locations_page1_beta_rational.png){#fig:results-rat-all-p1 width=100%}

![UDE performance for 14 US states under the rational $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline. (Part 2)](present_results_panel_all_locations_page2_beta_rational.png){#fig:results-rat-all-p2 width=100%}

![UDE performance for 14 US states under the rational $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline. (Part 3)](present_results_panel_all_locations_page3_beta_rational.png){#fig:results-rat-all-p3 width=100%}

![UDE performance for 14 US states under the rational $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline. (Part 4)](present_results_panel_all_locations_page4_beta_rational.png){#fig:results-rat-all-p4 width=100%}

![UDE performance for 9 US states under the mixed $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline. (Part 1)](present_results_panel_all_locations_page1_beta_mixed.png){#fig:results-mix-all-p1 width=100%}

![UDE performance for 14 US states under the mixed $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline. (Part 2)](present_results_panel_all_locations_page2_beta_mixed.png){#fig:results-mix-all-p2 width=100%}

![UDE performance for 14 US states under the mixed $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline. (Part 3)](present_results_panel_all_locations_page3_beta_mixed.png){#fig:results-mix-all-p3 width=100%}

![UDE performance for 14 US states under the mixed $\beta(I)$ form in idealised conditions. Each row shows one state; columns show the infectious trajectory over time, the transmission-rate $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline. (Part 4)](present_results_panel_all_locations_page4_beta_mixed.png){#fig:results-mix-all-p4 width=100%}

### H.2 UDE training varying the amount of noise

![Overlay of the UDE $\beta$ approximation for MA across increasing noise levels. Top row: infectious trajectory, $\beta(t)$, and $\beta$ vs $I/N$ (full range $[0,1]$); bottom row: $\beta$ vs $I/N$ zoomed to the in-sample and out-of-sample prevalence regions. Shaded bands = spread across retained multistart initialisations at each noise level.](noise_overlay.png){#fig:results_noise_overlay width=100%}

![CRPS as a function of noise level for three model outputs: infectious trajectory, $\beta(t)$ in-sample, and $\beta$ vs $I/N$ out-of-sample. Top row: UDE (solid, black circles) vs baseline (dashed, red circles); middle row: UDE only.](crps_vs_noise.png){#fig:noise_crps width=100%}

![UDE approximation across noise levels under the exponential $\beta(I)$ form for MA. Each row shows one noise level; columns show the infectious trajectory over time, $\beta(t)$ over time, and $\beta$ as a function of normalised prevalence $I/N$. Shaded bands = multistart initialisations; solid line = median; dashed red = baseline.](noise_small_multiples.png){#fig:results_noise width=100%}

### H.3 UDE training with limited data

![Recovery of the learned $\beta(I/N)$ in-sample and out-of-sample as training dataset length increases. Each panel overlays curves by training length; left column: full $I/N$ range $[0,1]$; right column: zoomed to training-period prevalence. Top row: UDE; bottom row: baseline.](recovery_overlay_select.png){#fig:recovery_overlay width=100%}

![CRPS of the UDE recovery as a function of training dataset length (days). Columns: infectious trajectory, $\beta(t)$, $\beta$ vs $I/N$. Rows: all training lengths; early growth phase 7–70 days; post-peak 77–365 days; rCRPS across all lengths. Solid blue = UDE; dashed red = baseline. Vertical dotted grey line marks the epidemic peak day.](recovery_crps_vs_trainlength.png){#fig:recovery_crps_trainlength width=100%}

![Recovery of $\beta(I/N)$ in-sample and out-of-sample at each training length (7–70 days, early growth phase). Each pair of panels shows one training length: left, full $I/N$ range $[0, 1]$; right, zoomed to training-period prevalence. Solid line = median UDE; shaded = multistart range; dashed red = baseline; black = ground truth.](recovery_small_multiples_group1_7-70d.png){#fig:recovery_trainlength_p1 width=100%}

![Recovery of $\beta(I/N)$ in-sample and out-of-sample at each training length (77–365 days, post-peak). Each pair of panels shows one training length: left, full $I/N$ range $[0, 1]$; right, zoomed to training-period prevalence. Solid line = median UDE; shaded = multistart range; dashed red = baseline; black = ground truth.](recovery_small_multiples_group2_77-365d.png){#fig:recovery_trainlength_p2 width=100%}

![1–4 week ahead forecasts for training lengths 7–70 days (early growth phase). Each column pair shows one training length; left panel: infectious trajectory; right panel: $\beta(t)$. Coloured bands = forecast horizons (one colour per week ahead); vertical dashed line = end of training.](prediction_small_multiples_group1_7-70d.png){#fig:prediction-small-mult-p1 width=100%}

![1–4 week ahead forecasts for training lengths 77–365 days (post-peak). Each column pair shows one training length; left panel: infectious trajectory; right panel: $\beta(t)$. Coloured bands = forecast horizons (one colour per week ahead); vertical dashed line = end of training.](prediction_small_multiples_group2_77-365d.png){#fig:prediction-small-mult-p2 width=100%}

![1–4 week ahead predictions using an expanding window approach, overlaid across training lengths. Top row: all training lengths; bottom row: early growth phase 7–70 days. Left: infectious trajectory; right: $\beta(t)$.](prediction_rolling_forecast_combined.png){#fig:prediction-p3 width=100%}

![CRPS of the infectious trajectory forecast on the log scale, plotted against training dataset length for 1–4 week ahead forecast horizons. Solid dark blue = UDE; dashed red = baseline. Vertical grey dotted line marks the epidemic peak day.](prediction_log_crps_vs_trainlength_by_horizon.png){#fig:log-crps-vs-trainlength-by-horizon width=100%}

![Predictive power of the UDE around the epidemic peak for five training lengths ending shortly before the peak. Each panel shows the infectious trajectory over time; shaded bands = 1–4 week ahead UDE forecasts (one colour per horizon); dashed red = baseline; vertical dashed grey = true epidemic peak day.](prediction_peak_zoom.png){#fig:peak-zoom width=100%}

![Predicted peak day (left) and peak magnitude (right) as a function of training length, for all training lengths (top row) and the early growth phase 7–70 days (bottom row). Solid dark blue = median UDE; shaded blue = range across initialisations; dashed red = baseline. Horizontal dashed black = true value; diagonal dotted line (left panels) marks the training-length-equals-peak-day threshold.](prediction_peak_analysis.png){#fig:peak-analysis width=100%}

# References

::: {#refs}
:::
