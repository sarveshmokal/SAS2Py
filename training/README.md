# Training

Contains datasets, final training scripts, and hyperparameter documentation.

## Structure

    training/
    |-- datasets/
    |   |-- training.json           164 SAS-to-Python translation pairs
    |   |-- test.json               20 held-out test examples
    |   +-- validation.json         31 validation examples
    |
    |-- scripts/
    |   |-- train_qwen_v6.py        Final Qwen 1.5B LoRA script (pushed by Sarvesh)
    |   |-- train_llama_v4.py       Final Llama 8B LoRA script (pushed by Swathi)
    |   +-- train_deepseek.py       Final DeepSeek 6.7B script (pushed by Tanuj)
    |
    +-- hyperparameters/
        +-- README.md               Exact parameters for all 3 models with version progression

## Dataset format

Each example is a JSON object with three fields:
- "instruction": Standard prompt text
- "input": SAS code to translate
- "output": Expected Python translation

## Note on dataset merge

For the final training run (v6 for Qwen, v4 for Llama), training.json and
validation.json were merged to maximize available training data (164 + 31 = 195).
Evaluation was done on the 20 held-out test examples.
