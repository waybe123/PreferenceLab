# PreferenceLab

Install with `pip install .` and run `preferencelab --help`. Tested locally on Windows with Python 3.12.9. The CLI exposes functions in `preferencelab.api`. Use `preferencelab COMMAND --help` for arguments. Commands include validate prepare train-sft train-dpo evaluate compare generate benchmark.

Run `python experiment.py > results.json` from a writable experiment directory containing the script after installation. This regenerates artifacts and may overwrite previous runs. See results.json for local measurements. CUDA memory counts PyTorch allocations only. Timings depend on hardware and include setup unless indicated.

## Byte-level preference optimization

Run `preferencelab generate`, then `preferencelab train-dpo --beta 0.1` and `preferencelab evaluate --adapter adapter`. Use train-sft for supervised training. Pass resume=True with the same output directory to restore LoRA and optimizer. Keep the base initialization and library versions fixed (torch 2.14.1, PEFT 0.22.0, Transformers 4.57.6). Extract adapters.zip in the working directory for compare.

prepare(path,limit,template) reads JSON arrays or JSONL with prompt, chosen and rejected strings. Use one {} in the template. Each UTF-8 byte is a token. Pairs exceeding 96 positions are filtered. scores(model,rows) returns response log sums including EOS and counts. dpo(policy,ref,beta) takes [pairs,2] log sums and minimizes negative log sigmoid of the scaled reference-relative margin. The cache is in memory per training run. Use small files as evaluation batches the test split together.

The two-layer random GPT-2 experiment tests a constant yes preference on positive integers. Accuracy measures forced choice on 16 held-out prompts. Length alone predicts the label and normalized accuracy is already perfect at initialization. No human labels, general alignment claims or pretrained weights. Small and large denote beta 0.1 and 0.5. Reference timings cover 20 evaluations versus reads after cache construction.
