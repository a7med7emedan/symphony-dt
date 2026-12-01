# Governance and reports

```python
from symphony_dt.governance import RunManifest, ProvenanceDocument, data_card_markdown
manifest = RunManifest.create("evaluate", model="pd_v2", dataset_fingerprint=ds.fingerprint(),
                              seeds={"bootstrap": 20261021})
manifest.write("manifest.json")
ProvenanceDocument.for_run("evaluate", {"data": ds.fingerprint()}, {"scores": scores.sha256()}).write("prov.json")
print(data_card_markdown(ds, source="my cohort"))
```

- `freeze_spec`, `require_frozen` and `DeviationRecord` implement [pre-registration](../concepts/governance.md).
- `model_card_markdown` returns the model card with verified digests.
- `tripod_ai_items` and `tripod_ai_report` help you report your own study against TRIPOD+AI.
- `probast_items` and `probast_appraisal` help you appraise a study against PROBAST+AI; see below.
- `reproduce(manifest)` reruns a recorded CLI command and compares output digests.
- `symphony_dt.report.write_html_report` writes a self-contained HTML report.

## PROBAST+AI appraisal (TESTED)

PROBAST appraises prediction model studies in four domains: participants and data sources, predictors, outcome and
analysis. PROBAST+AI updates it in two parts. The development part rates concern for the quality of how a model was
built. The evaluation part rates the risk of bias in its performance estimates. `probast_items` lists our paraphrased
prompts for one part, each with an id. `probast_appraisal` turns your answers into domain and overall judgements.

```python
from symphony_dt.governance import probast_appraisal, probast_items

answers = {item["id"]: "yes" for item in probast_items("evaluation")}
answers["analysis.sample_size"] = "no information"
appraisal = probast_appraisal(
    answers,
    part="evaluation",
    applicability={"participants": "low", "predictors": "low", "outcome": "unclear"},
    title="PROBAST+AI appraisal of my study",
)
print(appraisal.overall, appraisal.applicability_overall)  # unclear unclear
print(appraisal.to_markdown())
```

Answers are yes, probably yes, probably no, no, no information or not applicable. A domain is high when any answer
is no or probably no. It is low when every applicable answer is yes or probably yes. It is unclear otherwise,
including when a prompt is left unanswered. The overall judgement is low when every domain is low, high when any is
high and unclear otherwise. Applicability concern is rated by you for the first three domains and combined the same
way.

The rule gives a default judgement for the assessor to review. Both tools say a no answer does not by itself force a high rating.
Pass `overrides={"analysis": ("low", reason)}` to change a domain, or `overall_override` for the overall call. One
case is a model evaluated only within its development data: PROBAST allows a low rating after a very large fit with
internal validation. The table keeps both the rule's judgement and yours, with the reason.

The prompts paraphrase the signalling questions and are not the tool itself. For the authoritative wording,
numbering and elaboration, see Wolff et al. (2019, Ann Intern Med 170:51-58). See also Moons et al. (2025, BMJ
388:e082505). Answers are not prefilled from a run, since each one is a judgement about study design and
conduct. An appraisal describes how a study was done and reported. It makes no causal, treatment or deployment claim.
