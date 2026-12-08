# Task-conditioned physical capability screening

Companion simulation code and synthetic data for:

**Task-Conditioned Physical Capability Screening for Degraded Equipment in Unmanned Factories**

The benchmark evaluates a physical-state-to-task-capability interface for a
digital twin. A two-degree-of-freedom frequency-response surrogate maps
normalized stiffness and local-damage severity to task-specific RMS
displacement limits. All data are simulated. The prospective LLM allocation
and question-answering interface is not implemented or evaluated here.

## Reproduce

Use Python 3.12. The reported experiment used Python 3.12.16 and NumPy 2.3.5.

```bash
python -m pip install -r requirements.txt
python manuscript_simulation.py
```

The script writes JSON outputs into `results/`. It runs all 18 scenarios and
replaces the corresponding numerical JSON files. Figure SVG/PNG files are
included as saved manuscript assets; the Python script does not redraw them.
No external service, API key, account or LLM call is required to run the code.

## Experimental design

- Four screening policies: fixed capability, scalar health, physical point,
  and a nine-state sampled physical envelope.
- 80 paired episode seeds (10000–10079), with 24 requested tasks per episode.
- 18 scenarios: four original settings and seven excitation variants, each
  evaluated with matched and unmodeled excitation assumptions.
- Scalar baseline: degree-six total-order polynomial fitted to log response
  on 12000 independent samples (seed 3001). Training covers the entire noisy
  observation domain: stiffness [0.45, 1.10], damage [0, 1], force [60, 180] N,
  and all four candidate speeds.
- Excitation variants: frequency ratio 2.4 or 3.2; damage gain 65 or 195 N;
  speed exponent 0 or 2.8; background amplitude 0 N. Other parameters retain
  their nominal values.
- Matched variants refit the scalar baseline under the changed response law;
  unmodeled variants perturb only the reference model.

## Nominal results

All three columns below use the number of **requested** tasks as denominator.

| Screening | Admission (%) | Qualified completion (%) | Violations (%) |
| --- | ---: | ---: | ---: |
| Fixed capability | 100.00 | 78.96 | 21.04 |
| Scalar health | 70.16 | 67.92 | 2.24 |
| Physical point | 79.06 | 76.25 | 2.81 |
| Physical envelope | 65.78 | 65.68 | 0.10 |

Point screening does not dominate the scalar policy on both completion and
violations. Envelope screening reduces violations by rejecting more work.
The envelope is a sampled maximum, not a certified uncertainty bound.
Model and excitation mismatch can weaken the apparent benefit.

## Files

| File | Contents |
| --- | --- |
| `manuscript_simulation.py` | Complete numerical experiment |
| `requirements.txt` | Pinned numerical dependency |
| `results/results.json` | Episode means and 1.96-SE interval half-widths |
| `results/episode_metrics.json` | All episode-level metrics |
| `results/scenario_parameters.json` | Reference/evaluator scenario definitions |
| `results/availability_audit.json` | Input-gate checks and service call counts |
| `results/paired_differences.json` | Nominal envelope-minus-comparator differences |
| `results/example_trace.json` | Example nominal envelope trajectory |
| `results/response_curves.json` | Full equal-health response curves |
| `results/*.svg`, `results/*.png` | Saved manuscript figures |

The script runs six input-validity checks. Unavailable refers to invalid or
stale input records, not task inadmissibility. All simulated benchmark records
are valid, so unavailable counts are zero.

## Interpretation

RMS displacement compliance is a synthetic constraint, not a measured
product-quality outcome or a machine failure rate. The two-mass dynamics,
excitation amplitudes, task limits and degradation drift are controlled
assumptions. These files do not establish field reliability improvement,
calibrated bearing damage growth or live LLM performance.
