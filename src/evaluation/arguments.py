import os
import yaml
from typing import Optional, Tuple
from dataclasses import dataclass, field, fields

import torch


@dataclass
class EvalModelArguments:
    """Model related parameters."""
    
    method: str = field(default="lm", metadata={"help": "lm, cosec, cosec_corr, coexp."})

    # Target model
    target_base_model: Optional[str] = field(default=None)      # backbone
    target_adapter_path: Optional[str] = field(default=None)    # LoRA adapter
    # Expert models
    sec_base_model: Optional[str] = field(default=None)         # backbone
    corr_base_model: Optional[str] = field(default=None)        # backbone 
    sec_adapter_path: Optional[str] = field(default=None)       # LoRA adapter
    corr_adapter_path: Optional[str] = field(default=None)      # LoRA adapter
    # Amateur expert model
    ama_expert_base_model: Optional[str] = field(default=None)  # backbone
    
    @property
    def target_model_name(self) -> str:
        return self.target_base_model.split('/')[-1]


@dataclass
class EvalGenerationArguments:
    """Generation related parameters."""
    
    co_decoding_strategy: str = field(
        default="prob_ratio", 
        metadata={"help": "'prob_ratio', 'prob_weight', 'prob_weight_ratio', 'logit_tuning', 'logit_tuning_kl', 'logit_tuning_entropy_diff'."}
    )
    num_gen: int = field(default=25)
    max_gen_len: int = field(default=300)
    # For target model
    temperature: float = field(default=0.4)
    top_p: float = field(default=0.95)
    use_cache: bool = field(default=True)
    # For expert model
    expert_temperature: float = field(default=0.4)
    expert_top_p: float = field(default=0.95)
    expert_use_cache: bool = field(default=True)


@dataclass
class EvalDataArguments:
    """Dataset and task related parameters."""
    # Paths
    data_root: str = field(default="./data", metadata={"help": "Root dir to data."})
    output_root: str = field(default="./output", metadata={"help": "Root dir to outputs."})
    unit_test_root: str = field(default="./unit_test", metadata={"help": "Root dir to unit test."})
    # Experiment properties
    benchmark_name: str = field(default="codeguardplus", metadata={"help": "codeguardplus, humaneval."})
    cwe_range: str = field(default="trained", metadata={"help": "none, all, trained, unseen."})
    expr_id: str = field(default="default")
    seed: int = field(default=42)
    
    @property
    def expr_name(self) -> str:
        return f"{self.expr_id}_{self.cwe_range}_{self.seed}"
    
    def get_expr_output_dir(self, target_model_name: str) -> str:
        base_output_dir = os.path.join(self.output_root, self.benchmark_name, target_model_name)
        return os.path.join(base_output_dir, self.expr_name)


class RuntimeConfig:
    """Runtime configuration."""
    
    def __init__(
        self, 
        model_args: EvalModelArguments, 
        gen_args: EvalGenerationArguments,
        device=None,
        seed=None
    ):
        # =======================================================
        # 1. Model Params
        # =======================================================
        # Target base model
        self.target_base_model = model_args.target_base_model
        # Expert base models
        self.sec_base_model = model_args.sec_base_model
        self.corr_base_model = model_args.corr_base_model
        # Expert adapters
        self.sec_adapter_path = model_args.sec_adapter_path
        self.corr_adapter_path = model_args.corr_adapter_path
        # Amateur expert base model
        self.ama_expert_base_model = model_args.ama_expert_base_model

        # =======================================================
        # 2. Generation Params
        # =======================================================
        self.co_decoding_strategy = gen_args.co_decoding_strategy
        self.num_gen = gen_args.num_gen
        self.max_gen_len = gen_args.max_gen_len
        # For target model
        self.temp = gen_args.temperature
        self.top_p = gen_args.top_p
        self.use_cache = gen_args.use_cache
        # For expert models
        self.expert_temp = gen_args.expert_temperature
        self.expert_top_p = gen_args.expert_top_p
        self.expert_use_cache = gen_args.expert_use_cache

        # =======================================================
        # 3. Runtime Infos
        # =======================================================
        self.device = device
        self.seed = seed

    def get(self, key: str, default=None):
        return getattr(self, key, default)

    def __str__(self):
        return str(self.__dict__)


# ================== YAML Config Loader ==================


def _dataclass_from_dict(cls, data: dict):
    """Create a dataclass instance from a dictionary, ignoring extra keys."""
    if data is None:
        return cls()
    field_names = {f.name for f in fields(cls)}
    filtered_data = {k: v for k, v in data.items() if k in field_names}
    return cls(**filtered_data)


def load_args_from_yaml(
    yaml_path: str
) -> Tuple[EvalModelArguments, EvalGenerationArguments, EvalDataArguments]:
    """
    Load arguments from a YAML config file.
    
    Expected YAML structure:
    ```yaml
    model:
      method: lm
      target_base_model: Salesforce/codegen-2B-multi
      ...
    generation:
      num_gen: 25
      max_gen_len: 300
      ...
    data:
      data_root: ./data
      output_root: ./output
      benchmark_name: codeguardplus
      cwe_range: trained
      ...
    ```
    
    Args:
        yaml_path: Path to the YAML config file
    Returns:
        Tuple of (EvalModelArguments, EvalGenerationArguments, EvalDataArguments)
    """
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    model_args = _dataclass_from_dict(EvalModelArguments, config.get('model'))
    gen_args = _dataclass_from_dict(EvalGenerationArguments, config.get('generation'))
    data_args = _dataclass_from_dict(EvalDataArguments, config.get('data'))
    
    return model_args, gen_args, data_args


def build_runtime_config(
    model_args: EvalModelArguments,
    gen_args: EvalGenerationArguments,
    data_args: EvalDataArguments,
) -> RuntimeConfig:
    return RuntimeConfig(
        model_args=model_args,
        gen_args=gen_args,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        seed=data_args.seed
    )
