# Statistical inference and shot allocation in semiparametric quantum regression

Research code by Fatemeh Hosseini and Omid Karimi, Semnan University.

This repository contains Python implementations of corrected regression moments, cross-fitted residual scores and measurement allocation rules. It includes simulation records and derived public-use NHANES data. All circuits are simulated using classical state vectors and multinomial sampling. No hardware account or access token is needed.

## Quick start

Use Python 3.12. Run the following in the project root on Linux or macOS.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_checks.py
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. The remaining Python commands work from the same directory.

The check reads the compressed records automatically and works in a temporary directory. It verifies the saved allocation results, recomputes summaries from replicate records and generates eight plots. It leaves the repository unchanged. The full Monte Carlo experiments are separate and take considerably longer.

## Local data setup

The Python sources and key result tables are available directly in the repository. Keep both ZIP files in the repository root. After cloning or downloading the repository, run the following command before using individual analysis, plotting or verification scripts.

    python unpack.py

This restores the saved CSVs to their expected paths. To also restore earlier exploratory studies, run the following instead.

    python unpack.py --all

Existing files are preserved. For a fresh baseline, start with a clean copy. The quick check above works without either unpacking step.

## Project map

| Location | Contents |
| --- | --- |
| [simulation/experiments](simulation/experiments) | Versioned generators, fitting procedures, simulation records and numerical variance checks |
| [simulation/proxy](simulation/proxy) | Validation of classical allocation under equal and unequal observation weights |
| [expanded](expanded) | Main NHANES analysis, tuning, held-out errors, sensitivity studies and measurement budgets |
| [audit](audit) | Recomputed simulation summaries from `python sim_audit.py` |
| [data-results.zip](data-results.zip) | Public-use analysis data, replicate records and numerical summaries |
| [exploratory.zip](exploratory.zip) | Historical analyses of the earlier cohort, including feature screening, data re-uploading, kernels and stagewise fits |
| [CITATION.cff](CITATION.cff) | Citation metadata |

Key outputs include [held-out prediction errors](expanded/overall_summary.csv), [the allocation comparison](expanded/review_results.csv) and [the proxy simulation](simulation/proxy/summary.csv).

## Data and verification

The source is the [National Center for Health Statistics NHANES public-use release](https://wwwn.cdc.gov/nchs/nhanes/) for August 2021 through August 2023. The included CSVs contain participant-level public-use survey measurements. Use them for statistical analysis and respect the original data-use conditions. The public survey key `SEQN` links the modules.

The main input `expanded/analysis_complete_cases.csv` retains only 18 analysis fields for 5,249 initial complete cases. The primary cohort contains 5,121 participants with positive phlebotomy weights (`WTPH2YR`). The fasting analysis contains 2,631 complete cases with positive fasting weights (`WTSAF2YR`). Original sex codes 1 and 2 are converted to a female indicator in the regression. The five partitions share participants and keep each stratum-specific primary sampling unit together.

No downloads are required to run the analyses from the supplied CSVs. For an independent check against the original survey release, place the following ten uncompressed SAS transport files together in a local directory outside this repository.

```text
DEMO_L.xpt  GHB_L.xpt   BMX_L.xpt  HDL_L.xpt  BPXO_L.xpt
HSCRP_L.xpt TCHOL_L.xpt VID_L.xpt  GLU_L.xpt  INS_L.xpt
```

```bash
python check_data.py /path/to/nhanes-xpt
```

This optional check reconstructs the cohorts and compares all selected identifiers and analysis fields. Values below 1e-50 in absolute magnitude are treated as zero for the two survey weights to handle SAS numeric conversion.

## Regenerate plots

Run these commands from the repository root to keep the figures in the local `figures/` directory.

```bash
python simulation/make_figures.py
python expanded/eda_aligned.py
python expanded/results_plots.py
```

## Full reruns

The following commands overwrite numerical outputs alongside the inputs. Use a separate working copy to preserve a baseline for comparison. The shell loops use Bash.


### NHANES experiments

Run these commands from the project root.

    cd expanded
    python expanded.py
    python classical_sensitivity.py
    python summarize.py
    python ablation.py
    for s in 0 1 2 3 4; do
      python shot_sensitivity.py expanded "$s"
      python allocation_review.py "$s"
    done
    python summarize_sensitivity.py
    python review_summary.py
    python eda_aligned.py
    python results_plots.py
    cd ..

Table 9 averages 10 batches in the uniform experiment. The noCZ files contain a separately retuned model with all controlled-Z gates removed. Their method names inherit the labels of the original models. Use the quantum corrected row of these files for the gate ablation. The fixed-setting shot diagnostic uses batches 0 through 7 for every partition. The first partition in a historical run had 20 batches and was truncated to the same eight here.

Table 10 uses 60 batches in each of 25 training fits, including the first 12 original batches. The 12,000 records in review_coefs_*.csv represent eight methods evaluated on the same cohort. The classical allocation proxy is post hoc. The final regression uses the quantum features in every row. review_design_*.csv records the quantum-pilot budgets. The other allocation budget constraints are checked in code. The RMSE and MAE are averages over partitions and batches after combining held-out errors over folds. The coefficient targets are the regularized exact-feature fits conditional on selected settings.

* review_results.csv contains the values of Table 10, including scaled BMI and sex discrepancies.
* review_mcse.csv uses the quantum pilot minus each comparator. Its percentage column uses the comparator as denominator.
* single_stage_contrasts.csv gives the comparator minus the single-stage classical proxy. The percentage reductions use the quantum pilot as the reference for that comparison. Monte Carlo errors condition on the data, folds and tuning.
* stage_sensitivity.csv separates the initial 12 batches and the remaining 48. signed_discrepancies.csv supplies mean slopes and signed differences.
* Figures 3 through 6 are generated by eda_aligned.py. Figures 7 and 8 are generated by results_plots.py.

### Simulation experiments

Reproduce the classical allocation proxy study from the project root with

    python simulation/proxy/validate_proxy.py

The sample generator and fit routines are local copies from the vector experiments. The 500 independent replicates are shared within each comparison. Six rules, two weight patterns and two generators give 12,000 rows. In summary.csv shot is the mean coordinate squared discrepancy from the exact-feature estimate and total is the MSE with respect to the structural slopes. Multiply both by 1,000 to obtain the reported scales. With equal weights the weights-only design reuses uniform measurements. No survey sampling mechanism was simulated.

For the other simulations, run commands from the corresponding simulation/experiments/ directory. Use one BLAS thread for reproducibility. Run `python sim_audit.py` from the root to reaggregate the saved replicate records.

* V02 for Tables 1 and 2. Run python hybrid.py, python pooling.py and python check_variance.py.
* V03 for Table 3. Run python orthogonal.py, python orthogonal.py --shared and python check_orthogonal.py.
* V04 for the original exploratory run. Use python adaptive.py 30.
* V05 for Table 5. Use python benchmark.py 500 300 4 .9 8513 and python compact_benchmark.py.
* V06 for Tables 4 and 7. Use the following commands in V06.

      for i in 0 1 2 3; do
        mkdir -p batches/$i
        cp adaptive.py pilot.py hybrid.py batches/$i/
        (cd batches/$i && SEED_OFFSET=$((1000+125*i)) OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python adaptive.py 125)
      done
      python aggregate_v06.py

* V07 for Table 6. Run python vector_sim.py.
* V08 for the fixed-budget experiment. Use python extended.py budget and python budget_oracle.py.

Figures 1 and 2 are rebuilt by python simulation/make_figures.py from the saved vector_summary.csv and budget_summary.csv in simulation/summaries/. If rerunning the simulations, refresh these two CSVs from V07 and V08 respectively before regenerating the figures.

### Scope of the checks

The checks cover the main saved results and plot generation. The historical experiments in `exploratory/` have their own settings and may resume from existing outputs. Their estimates should be kept separate from the primary analysis.
