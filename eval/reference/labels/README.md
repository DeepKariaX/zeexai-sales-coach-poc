# Gold labels

One YAML file per recording (`<call>.yaml`), written by a human from the audio, independent of the pipeline output.

```yaml
call: Mock_Call_01
annotator: <name>
method: listened to full audio; statuses per config/checklist.yaml definitions
checklist:            # every checklist item id -> covered | incomplete | missed | not_applicable
  business_performance: covered
  current_demand: incomplete
  # ...
entities:
  products: [Brand A, Brand B]      # company/product names mentioned
  competitors: [Competitor X]       # competing brands/companies mentioned
fact_categories: [stock_info, pricing, scheme, objection, commitment, follow_up, demand_signal]  # those present
```

Reference transcripts go in `../transcripts/<call>.txt`: verbatim, one utterance per line, optional `R:` / `P:` speaker prefix.
Use the same script convention as the engine output (Hindi in Devanagari, English words in Latin), or WER measures script differences instead of recognition errors.
