# LLM SFT & QLoRA Benchmark
English medical examination QA with Qwen2.5-1.5B-Instruct. Deployment-first V1. No measured results yet.

## Run on Colab CUDA
Use a fresh GPU runtime, clone the repository, then run:

```bash
pip install -r requirements.txt
python -m src.train --config configs/qlora.yaml
python -m src.evaluate --config configs/qlora.yaml
python -m src.benchmark --config configs/qlora.yaml
```

PyTorch is supplied by Colab. Restart the runtime after dependency installation if needed. For a smoke test change train_samples to 16, validation_samples to 8 and test_samples to 8; restore defaults for the initial benchmark. Do not interpret smoke-test accuracy as a meaningful result. Dataset access/schema and license must be verified before publication: https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options and https://github.com/jind11/MedQA . No dataset is bundled. Original splits are used; training and validation examples exceeding context are filtered. Test subset is fixed by seed; accuracy counts invalid responses as incorrect. Baseline uses the same quantized model with adapter disabled. Latency includes generation and GPU synchronization, excludes tokenization and warmup; single-run measurements are preliminary. Record exact package versions and GPU when reporting results.

## Publish and deploy
Authenticate using `hf auth login` or Colab `huggingface_hub.login()` with a write token. Never commit tokens.

```bash
python -m scripts.publish_model --config configs/qlora.yaml --hub-id YOUR_USER/qwen-medqa-qlora
```

Review model card and dataset/model terms before making the initially private model public. Create a Gradio Space and copy `app/` contents to its root. Set ADAPTER_ID in Space variables and HF_TOKEN as a secret if necessary. CPU deployment uses FP32, so output and speed can differ from NF4 GPU evaluation. Free CPU speed is unverified. Save outputs to Drive before Colab disconnects; copy only reviewed small aggregate metrics into a tracked results directory.

## Scope
V1 QLoRA pipeline, held-out evaluation, adapter publishing and comparison demo. LoRA config is provided for later comparison; cross-model and ablation experiments are deferred. No clinical use. Original code license is determined by the existing repository LICENSE; third-party terms remain separate.
