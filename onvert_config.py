import shlex

import yaml

cmd = """llamafactory-cli train \
    --stage sft \
    --do_train True \
    --model_name_or_path /hsdata/models/llm/safetensors/Spark-X2.6/ \
    --preprocessing_num_workers 16 \
    --finetuning_type lora \
    --template spark \
    --flash_attn auto \
    --enable_liger_kernel True \
    --dataset deepseek41_nemotron \
    --cutoff_len 120000 \
    --learning_rate 5e-05 \
    --num_train_epochs 3.0 \
    --max_samples 100000 \
    --seed 42 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 7 \
    --lr_scheduler_type cosine \
    --max_grad_norm 1.0 \
    --logging_steps 5 \
    --save_steps 100 \
    --warmup_steps 0 \
    --packing True \
    --neat_packing True \
    --enable_thinking True \
    --report_to tensorboard \
    --output_dir /hsdata/models/llm/safetensors/Spark-X2.6-lora/ \
    --bf16 True \
    --plot_loss True \
    --trust_remote_code True \
    --ddp_timeout 180000000 \
    --include_num_input_tokens_seen True \
    --optim adamw_torch \
    --adapter_name_or_path /hsdata/models/llm/safetensors/Spark-X2.6-experiment/ \
    --quantization_bit 4 \
    --quantization_method bnb \
    --double_quantization True \
    --lora_rank 1024 \
    --lora_alpha 2048 \
    --lora_dropout 0 \
    --loraplus_lr_ratio 1 \
    --lora_target all \
    --additional_target input_layernorm,post_attention_layernorm,norm \
    --val_size 0.002 \
    --eval_strategy steps \
    --eval_steps 100 \
    --per_device_eval_batch_size 4"""

tokens = shlex.split(cmd)
config = {}

i = 0
while i < len(tokens):
    if tokens[i].startswith("--"):
        key = tokens[i][2:]
        if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            val = tokens[i + 1]
            # Convert strings to booleans, ints, or floats
            if val.lower() == "true":
                val = True
            elif val.lower() == "false":
                val = False
            else:
                try:
                    val = int(val) if "." not in val and "e" not in val.lower() else float(val)
                except ValueError:
                    pass
            config[key] = val
            i += 2
            continue
        else:
            config[key] = True
    i += 1

with open("train_config.yaml", "w") as f:
    yaml.dump(config, f, sort_keys=False)

print("Saved to train_config.yaml!")
