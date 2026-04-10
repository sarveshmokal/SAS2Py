# Experiments

Contains all training experiment versions for each model, organized by model name.

## Structure

    experiments/
    |-- qwen/training_scripts/       Qwen 1.5B: base eval + v2-v7 (8 scripts)
    |-- llama/training_scripts/      Llama 8B: v1-v7 (7 scripts)
    +-- deepseek/training_scripts/   DeepSeek 6.7B: Tanuj's scripts

## How to read experiment history

Each training script contains a header comment block documenting:
- The hyperparameter changes from the previous version
- The reason for the change (e.g., "val loss plateaued at epoch 1.6")
- The expected outcome

The version numbers correspond to the evaluation results in results/evaluation_metrics/.
For example, experiments/qwen/training_scripts/step2_finetune_lora_v6.py produced
the results in results/evaluation_metrics/qwen/eval_finetuned_v6/.

## Hyperparameter summary

See training/hyperparameters/README.md for a consolidated table of all
hyperparameters across all versions.
