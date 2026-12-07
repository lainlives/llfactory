# Fine-Tuning Spark2.5 with LLaMA-Factory

Spark2.5 (`Spark2_5ForCausalLM`) is a hybrid sliding-window/full-attention model with headwise
attention output gates (`q_k_v_proj`, `g_proj`, `out_proj`) and MoE-free GELU MLPs
(`gate_proj`, `up_proj`, `down_proj`). It loads through `trust_remote_code` and uses the `spark`
chat template.

The weights are distributed as a local checkpoint, so point `model_name_or_path` at the model
directory (e.g. the `Spark-X2.6` symlink in the repository root).

## Requirements

- `transformers>=5.9.0` (required to load the model configuration; older versions are also supported)
- FlashAttention-2 is optional, the template falls back to SDPA

## Command Line

Full-parameter SFT with the Muon optimizer (recommended by the Spark authors):

```bash
llamafactory-cli train examples/train_full/spark_full_sft.yaml
```

Muon routes the 2-D matrices to Newton-Schulz orthogonalization and the rest (RMSNorm weights) to
AdamW. The log line `Using Muon optimizer with N Muon params and M AdamW params.` shows 6 Muon
params per layer: `q_k_v_proj`, `g_proj`, `out_proj`, `gate_proj`, `up_proj`, `down_proj`.

LoRA SFT uses the default AdamW optimizer (do not set `use_muon` with LoRA):

```bash
llamafactory-cli train examples/train_lora/spark_lora_sft.yaml
```

Chat with a checkpoint:

```bash
llamafactory-cli chat examples/inference/spark.yaml  # template: spark, enable_thinking: true
```

Thinking mode is controlled by `enable_thinking` (`true` by default for the `spark` template).
The default system message receives the `thinking_effort` instruction that the checkpoint's chat
template defines, and `reasoning_effort` accepts `high` or `low` (other values are ignored).

The template reproduces the prompt of the checkpoint token for token: every bot turn ends with the
`think` token, which is therefore part of the prompt (as in the official
`apply_chat_template(..., add_generation_prompt=True, enable_thinking=True)` example), and the
assistant text is the training target. With `enable_thinking: false` the prompt ends with
`</think` and no instruction is added.

## Grading without the thinking block

Reasoning models write a thinking block before the answer, so text metrics such as BLEU and ROUGE
punish the model for the reasoning style rather than the answer. Set `hide_thought_in_eval` to
drop the thinking block (and its markers) from **both the prediction and the reference** before the
metrics are computed and before the predictions are written to `generated_predictions.jsonl`:

```bash
llamafactory-cli train examples/extras/nlg_eval/spark_predict.yaml  # hide_thought_in_eval: true
```

The option only affects evaluation and prediction; it is rejected when no evaluation is requested,
and it never changes SFT training, where the thinking tokens still receive loss. Text metrics need
the optional metric dependencies: `pip install -r requirements/metrics.txt`.

## WebUI

```bash
llamafactory-cli webui
```

1. Pick **Spark-X2.6** in the **Model name** dropdown. The model path (override with the
   `SPARK_X2_6_MODEL` environment variable) and the **spark** template are filled in automatically.
2. Choose the fine-tuning method. **full** matches the Muon recipe above; **lora** keeps AdamW.
3. Select the dataset and start training from the **Train** tab.
4. The **Chat** tab streams responses; the thinking section is rendered from the `think` and
   `</think` tokens of the template, and the **Enable thinking** checkbox switches modes.

## Notes

- The model keeps one RoPE configuration per layer type (`full_attention`: theta `5e6` with 25%
  partial rotary; `sliding_attention`: theta `1e4` with full rotary). LLaMA-Factory patches the
  transformers RoPE validator so this layout loads on `transformers>=5.9` and strips the stray
  global entry that transformers injects into that mapping.
- `rope_scaling` is not supported together with per-layer-type RoPE; keep it at `none`.
