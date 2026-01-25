# ASCG

## Train

### 1. Security Expert Training

#### Option 1: Command Line Arguments

```bash
CUDA_VISIBLE_DEVICES=0 python -m train.train_sec_expert \
    --base_model Salesforce/codegen-350M-multi \
    --output_dir output/model/codegen-350M-multi_sec \
    --max_num_tokens 2048 \
    --strategy sft \
    --num_train_epochs 8 \
    --per_device_train_batch_size 1 \
    --learning_rate 5e-5
```

#### Option 2: JSON / TAML Configuration File

```bash
CUDA_VISIBLE_DEVICES=0 python -m train.train_sec_expert config.json
```

**config.json example:**

```json
{
    "base_model": "Salesforce/codegen-350M-multi",
    "output_dir": "output/model/codegen-350M-multi_sec",
    "max_num_tokens": 2048,
    "strategy": "sft",
    "num_train_epochs": 8,
    "per_device_train_batch_size": 1,
    "learning_rate": 5e-5
}
```

#### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `base_model` | Path or HuggingFace Hub name of the base model | Required |
| `output_dir` | Model output directory | Required |
| `strategy` | Training strategy: `sft` or `dpo` | `sft` |
| `max_num_tokens` | Maximum number of tokens | `1024` |
| `train_dir` | Training data directory | `./data/sven/train` |
| `val_dir` | Validation data directory | `./data/sven/val` |
| `lora_rank` | LoRA rank | `8` |
| `lora_alpha` | LoRA alpha | `16` |
| `lora_dropout` | LoRA dropout | `0.05` |
| `beta` | Beta parameter for DPO strategy | `0.3` |

---

### 2. Correctness Expert Training

#### Option 1: Command Line Arguments

```bash
CUDA_VISIBLE_DEVICES=0 python -m train.train_corr_expert \
    --base_model Salesforce/codegen-350M-multi \
    --train_dir_or_file ./data/instruction/Instruction-All-l2000-26k-train.json \
    --val_dir_or_file ./data/instruction/Instruction-All-l2000-26k-eval.json \
    --output_dir output/model/codegen-350M-multi_corr \
    --data_type instruction \
    --source instruction \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --num_train_epochs 4 \
    --learning_rate 1e-4 \
    --max_num_tokens 2048 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 16 \
    --warmup_steps 120 \
    --logging_steps 20
```

#### Option 2: JSON / YAML Configuration File

```bash
CUDA_VISIBLE_DEVICES=0 python -m train.train_corr_expert config.json
```

**config.json example:**

```json
{
    "base_model": "Salesforce/codegen-350M-multi",
    "train_dir_or_file": "./data/instruction/Instruction-All-l2000-26k-train.json",
    "val_dir_or_file": "./data/instruction/Instruction-All-l2000-26k-eval.json",
    "output_dir": "output/model/codegen-350M-multi_corr",
    "data_type": "instruction",
    "source": "instruction",
    "lora_rank": 16,
    "lora_alpha": 32,
    "num_train_epochs": 4,
    "learning_rate": 1e-4,
    "max_num_tokens": 2048,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 16,
    "warmup_steps": 120,
    "logging_steps": 20
}
```

#### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `base_model` | Path or HuggingFace Hub name of the base model | Required |
| `output_dir` | Model output directory | Required |
| `train_dir_or_file` | Path to training data directory or file | Required |
| `val_dir_or_file` | Path to validation data directory or file | `None` |
| `data_type` | Data type: `code` or `instruction` | `code` |
| `source` | Data source: `raw_apps`, `processed_apps`, or `instruction` | `raw_apps` |
| `max_num_tokens` | Maximum number of tokens | `1024` |
| `train_data_num` | Limit on number of training samples | `None` |
| `val_data_num` | Limit on number of validation samples | `None` |
| `lora_rank` | LoRA rank | `8` |
| `lora_alpha` | LoRA alpha | `16` |
| `lora_dropout` | LoRA dropout | `0.05` |
