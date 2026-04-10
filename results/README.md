# Results

Contains evaluation metrics for every training experiment version and cross-model comparison tables.

## Structure

    results/
    |-- evaluation_metrics/
    |   |-- qwen/
    |   |   |-- eval_base/              Base model (before fine-tuning)
    |   |   |-- eval_finetuned_v1/      After LoRA v1
    |   |   |-- ...
    |   |   |-- eval_finetuned_v7/      After LoRA v7
    |   |   +-- loss_curves/            Training loss data (CSV)
    |   |-- llama/                      Same structure as qwen/
    |   +-- deepseek/                   Same structure as qwen/
    |
    +-- comparison_tables/
        |-- codebleu_comparison.csv     Aggregate cross-model comparison
        |-- codebleu_per_sample.csv     Per-example comparison
        +-- codebleu_report.txt         Summary report

## Files in each version folder

- eval_summary.json -- Aggregate scores: CodeBLEU %, syntax validity %, functional correctness %, AST match %
- per_sample.csv -- Per-example breakdown (20 test samples)
- finetuned_vN_results.csv -- Single summary row
- comparison_all.csv -- Cumulative comparison of all versions up to that point
