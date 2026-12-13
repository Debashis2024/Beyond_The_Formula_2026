# Beyond the Formula (2026)

**Beyond the Formula: An Information-Theoretic Investigation of Self-Identification and Its Rejection in Early Buddhist Philosophy**

Research code for a manuscript in preparation, intended for the *Journal of Indian Philosophy*. No acceptance or completed empirical findings are claimed. The study asks whether the philosophical discourse function of a recurring Pāli formula depends on its surrounding discourse, rather than its grammatical polarity alone.

**Repository name:** `Beyond_The_Formula_2026`  
**Author:** Debashis Chatterjee (provisional; collaborators and contributions to be finalized).  
**Data:** [Early Buddhist Texts](https://huggingface.co/datasets/linhgiang/early-buddhist-texts), derived from [SuttaCentral Bilara](https://github.com/suttacentral/bilara-data). The provider reports 284,708 aligned records and CC0; the code pins the downloaded revision and records SHA-256, schema and retrieval date. Check the source-specific reuse terms before redistributing derived excerpts. The raw Parquet file is intentionally omitted from output ZIPs.

## Run in Google Colab (recommended)

1. Open `Beyond_The_Formula_Colab.ipynb` in Colab and select a CPU runtime. The notebook is self-contained; no repository clone is required.
2. Run the dependency cell and the implementation cell. The default configuration runs preparation and all 1,200 main simulation replicates plus 200 artificial leakage replicates. Set `QUICK_TEST=True` to test the workflow using one replicate per setting; do not use that output as publication evidence. Optional noisy-label experiments are off by default (set `NOISE_REPS=100` to include them).
3. The first execution generates and downloads `beyond_formula_run_outputs.zip`, with corpus audit, candidates, an annotation template, simulation results, plots and tables. It intentionally does **not** report fitted philosophical models without reviewed labels.
4. Extract `review/review_template.csv`, preserve every row and `event_id`, and save the completed form as `reviewed.csv` (UTF-8). Review the development rows first; verify the codebook and retrieval rules before working on confirmatory rows. Do not tune the methods using confirmatory labels.
5. In the notebook run the reviewed-analysis cell, upload the CSV and use the **same frozen run folder**. If Colab reset, restore the first output ZIP in a fresh session using the restore cell, then run the reviewed stage. The archive omits the source Parquet, but the frozen candidate and review manifests suffice for modelling. An optional Drive root preserves checkpoints across disconnects. Re-running preparation with a new output folder makes a new sampling manifest; do not mix reviews between runs.
6. Download the final output archive and retain it with the source code and this README. Send that archive for completing the manuscript. Send the first archive even if annotation is not yet available; the simulation and retrieval audit can still be interpreted.

## Local execution

```bash
python -m pip install -r requirements.txt
python analysis.py --stage all --out beyond_formula_run
# After human review:
python analysis.py --stage empirical --out beyond_formula_run --reviewed reviewed.csv
# Optional smoke run: use a different output directory
python analysis.py --stage all --out smoke_run --reps 1 --leak-reps 1
```

Other flags: `--revision COMMIT`, `--local-parquet FILE`, `--stage prepare`, `--stage simulate`, `--noise-reps 100`. The simulation CSV is checkpointed every ten completed replicates. Re-run the same configuration and output directory to resume. Empirical analyses write individual outputs as they finish, but a rerun refits models; it does not currently checkpoint fitted models. Progress bars report elapsed time and ETA. No GPU is required. Runtime depends on CPU, corpus size, duplicate graph and annotated sample; the full run has not been timed end to end on Colab.

## Annotation protocol (required for confirmatory analysis)

The three focal attitudes are appropriation (`etaṃ mama`), identification (`esohamasmi`) and self-ascription (`eso me attā`), including explicit negative variants. Formula detection, candidate referent suggestions and mechanical joining are not philosophical judgments. The source is Pāli, not Sanskrit. Use the source locator and surrounding discourse, not the polarity or a keyword alone. English translations are aids, not independent witnesses.

Editable fields in the review template:

| Field | Allowed values / purpose |
|---|---|
| `eligible` | `yes` or `no`; only genuine, attested focal events enter the reviewed sample |
| `boundary_verified`, `attitudes_verified` | `yes` for each eligible event after verifying exact boundaries and attitude/polarity |
| `referent` | `form`, `feeling`, `perception`, `formations`, `consciousness`, `collective`, `other`, `unknown` |
| `label_reader1`, `label_reader2`, `label_final` | `attribution`, `instruction`, `question_condition`, `other`, `unresolved` |
| `evaluation` | approved, criticized, not_explicit, ambiguous (optional) |
| `reason` | required textual justification or reason for exclusion, ideally with source location |
| `reader1_id`, `reader2_id` | distinct anonymous reader IDs; leave unavailable second reader blank |
| `codebook_version` | frozen protocol version |

- **Attribution:** reports an attitude held by a person/class.
- **Instruction:** prescribes or describes as correct a way of regarding an object.
- **Question/condition:** embeds an attitude in a question, supposition or conditional argument, without itself prescribing it.
- **Other:** determinate use outside the three named categories.
- **Unresolved:** insufficient evidence, inseparable functions, or unresolved ambiguity.

Use the nearest governing discourse move. Distinguish grammatical negation from approval/criticism; an affirmative quotation can occur in a rejection. For an eligible event that cannot be classified, select `unresolved`; do not invent a label. Mark boundary/attitude errors ineligible with a reason. Do not alter immutable candidate metadata. If the development review finds systematic extraction errors, English-only true hits or split/merge issues, revise the retrieval rules **before** freezing the confirmatory sample, then rerun in a fresh folder. This version does not implement automatic incorporation of corrected spans or English-only hits into the sampled Pāli event manifest. This limits the initial quantitative target to verified regex-retrieved Pāli events; the English-only and negative audit files support a transparent retrieval assessment. Report this limitation and revise the manuscript if required. Pāli context includes within-segment text; the English sensitivity excludes the whole aligned focal segment, making it a conservative, non-equivalent view.

Ideally two competent Pāli readers independently assess at least 100 confirmatory events (or all if fewer), then adjudicate. A single competent reader yields provisional quantitative results. Check institutional requirements if engaging readers in a formal study. No model will fit until all confirmatory eligibility and reasons are supplied. The pipeline requires at least 25 discourses, 15 components, 10 events per retained class and 3 viable outer folds; rare-class analyses are reduced or descriptive as specified in the manuscript. Automatic labels are never substituted for reviewed labels.

## Statistical design

- Candidate retrieval from explicit Pāli patterns; separate English-only and negative audit lists; natural segment ordering; original and normalized source segments retained. Offsets refer to NFC-normalized segments, not original byte offsets.
- Discourse components built before sampling using exact windows and exact Jaccard comparisons of word 5-gram sets, with 0.85 primary and 0.75/0.95 sensitivity thresholds. Repeated copies never cross the main grouped validation folds.
- Development whole components; remaining primary collections sampled by fixed-size stratified component sampling (census if at most 600 candidates). Inclusion probabilities are known; event count target is approximate because group sizes vary.
- Formula-only and masked Pāli context multinomial ridge-logistic models, training-fold-only feature selection and TF–IDF, nested grouped tuning and held-out prediction. Inner tuning uses an equal mean of normalized fold losses; when necessary two inner folds are allowed, whereas the outer analysis requires at least three. The ridge grid is scaled to normalized sample weights.
- Discourse-weighted paired log-score gain, conditional component-bootstrap intervals (2,000 resamples), prevalence and smoothed-cell baselines, Brier score, class recalls and calibration. Bootstrap intervals condition on fitted predictions; they are not full model-refitting or exact finite-population intervals.
- Exact formula wording, one-sided contexts, word-only model, window lengths, unmasked context, English context, cue removal, token shuffling, alternate grouping, event weighting, duplicate collapse, repeated splits, component deletion and higher probability clipping sensitivity. Matched substitution is a diagnostic, not a causal test.
- Binary simulations with exact Gauss–Hermite oracle, 12 settings × 100 replicates, group random effects and artificial fingerprint leakage. Optional label-error experiments.
- Predictive gain is not necessarily conditional mutual information: `G = I + E0 − E1`. Neither simulation nor predictive scores alone establish a philosophical doctrine.

## Output structure

```text
beyond_formula_run/
  data/          candidate events, clause table, provenance (raw parquet excluded from ZIP)
  review/        frozen review template, candidate precision audit, English-only and negative audit
  diagnostics/   schema, conflicts, source anchors, flow, grouping, agreement, configuration
  simulation/    checkpointed replicates, seeds, settings
  empirical/     review manifest, fold assignments, probabilities, tuning and substitution diagnostics
  tables/        CSV and LaTeX tables
  figures/       colorblind-accessible PNG (320 dpi) and vector PDF figures
```

First-run figures F1 and F5 describe corpus retrieval and simulations only. Reviewed-run figures F2–F4 contain empirical associations, predictive performance and robustness. No empty placeholder figures are passed off as empirical results. Tables use UTF-8; LaTeX tables with Pāli diacritics may require the manuscript's Unicode font setup or LuaLaTeX/XeLaTeX. Review tables and excerpt quotations manually before publication. The optional leave-one-Nikāya-out analysis and full unresolved-as-fifth-class refit are not automated in this release; unresolved counts and collection-specific gain diagnostics are exported. Retrieval audit decisions must be filled by reviewers; no recall is claimed without audit. Sensitivity cue list is a prespecified initial lexical list and requires expert review before final use.

## References

- Allon, M. (2022). Early Buddhist Texts: Their Composition and Transmission. *Journal of Indian Philosophy*. https://doi.org/10.1007/s10781-021-09499-6
- Shulman, E. (2022). The Play of Formulas in the Early Buddhist Discourses. *Journal of Indian Philosophy*. https://doi.org/10.1007/s10781-021-09491-0
- Polak, G. (2023). Who Identifies with the Aggregates? *Journal of Indian Philosophy*. https://doi.org/10.1007/s10781-023-09550-8
- Gethin, R. (1986). The Five Khandhas: Their Treatment in the Nikāyas and Early Abhidhamma. *Journal of Indian Philosophy*. https://doi.org/10.1007/BF00165825

## Reproducibility and license

Source code and notebook are provided for the research project. Choose and add a code license (e.g. MIT) when publishing the repository; source data and translations remain governed by their own terms. Do not commit sensitive reader identities. Cite the dataset snapshot, source edition and relevant philosophical scholarship in any article. Synthetic tests validate software paths, not real-data conclusions. The live corpus and full simulations have not been executed in the authoring environment.
