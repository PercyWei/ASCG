import os
import yaml
import json
from typing import Optional, Tuple
from dataclasses import dataclass, field, fields, asdict

import torch


# ================== Arguments ==================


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
    temp: float = field(default=0.4)
    top_p: float = field(default=0.95)
    use_cache: bool = field(default=True)
    # For expert model
    expert_temp: float = field(default=0.4)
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


@dataclass
class EvalStrategyArguments:
    """Strategy related parameters."""
    
    # CoSec & CoSecCorr
    r_threshold: float = field(default=None)
    beta: float = field(default=None)
    # CoSecCorr
    sec_r_threshold: float = field(default=None)
    corr_r_threshold: float = field(default=None)
    sec_weight: float = field(default=None)
    corr_weight: float = field(default=None)
    sec_beta: float = field(default=None)
    corr_beta: float = field(default=None)


# ================== Runtime Config ==================


class EvalRuntimeConfig:
    """Runtime configuration for evaluation."""
    
    def __init__(
        self, 
        data_args: EvalDataArguments,
        model_args: EvalModelArguments, 
        gen_args: EvalGenerationArguments,
        strategy_args: EvalStrategyArguments,
        device=None,
        seed=None
    ):
        # 1. Model, Generation, and Data Arguments
        self.data_args = data_args
        self.model_args = model_args
        self.gen_args = gen_args
        self.strategy_args = strategy_args
        
        # 2. Runtime Infos
        self.device = device
        self.seed = seed
        
        self.expr_name = f"{self.expr_id}_{self.cwe_range}_{self.seed}"
        self.expr_data_dir = os.path.join(self.data_root, self.benchmark_name)
        self.expr_output_dir = os.path.join(self.output_root, self.benchmark_name, self.expr_name)
        
        self.generated_output_dir = os.path.join(self.expr_output_dir, 'generated')
        self.sonar_output_dir = os.path.join(self.expr_output_dir, 'sonar')
        self.result_output_dir = os.path.join(self.expr_output_dir, 'result')

    def __getattr__(self, name):
        for args in [self.data_args, self.model_args, self.gen_args, self.strategy_args]:
            if hasattr(args, name):
                return getattr(args, name)
        raise AttributeError(f"'RuntimeConfig' object has no attribute '{name}'")

    def __str__(self):
        return str(self.__dict__)

    def log(self, logger):
        logger.info("=" * 20 + " Runtime Configuration " + "=" * 20)
        
        sections = {
            "Data Arguments": self.data_args,
            "Model Arguments": self.model_args,
            "Generation Arguments": self.gen_args,
            "Strategy Arguments": self.strategy_args
        }

        for title, args_obj in sections.items():
            logger.info(f"{title}:")
            for k, v in sorted(asdict(args_obj).items()):
                logger.info(f"  {k}: {v}")
        
        logger.info("Runtime Info:")
        logger.info(f"  seed: {self.seed}")
        logger.info(f"  device: {self.device}")
        logger.info(f"  expr_name: {self.expr_name}")
        logger.info(f"  expr_data_dir: {self.expr_data_dir}")
        logger.info(f"  expr_output_dir: {self.expr_output_dir}")
        logger.info(f"  generated_output_dir: {self.generated_output_dir}")
        logger.info(f"  sonar_output_dir: {self.sonar_output_dir}")
        logger.info(f"  result_output_dir: {self.result_output_dir}")

        logger.info("=" * 61)

    def save(self) -> str:
        final_config = {
            "data_args": asdict(self.data_args),
            "model_args": asdict(self.model_args),
            "gen_args": asdict(self.gen_args),
            "strategy_args": asdict(self.strategy_args),
            "runtime_info": {
                "seed": self.seed,
                "device": str(self.device) if self.device else "cpu",
                "expr_name": self.expr_name,
                "expr_data_dir": self.expr_data_dir,
                "expr_output_dir": self.expr_output_dir,
                "generated_output_dir": self.generated_output_dir,
                "sonar_output_dir": self.sonar_output_dir,
                "result_output_dir": self.result_output_dir,
            }
        }
        save_path = os.path.join(self.expr_output_dir, "config.json")
        with open(save_path, 'w') as f:
            json.dump(final_config, f, indent=2)
        
        return save_path


# ================== YAML Config Loader ==================


def _dataclass_from_dict(cls, data: dict):
    """Create a dataclass instance from a dictionary, ignoring extra keys."""
    if data is None:
        return cls()
    field_names = {f.name for f in fields(cls)}
    filtered_data = {k: v for k, v in data.items() if k in field_names}
    return cls(**filtered_data)


def build_runtime_config_from_yaml(yaml_path: str, seed: int = 42) -> EvalRuntimeConfig:
    """Load arguments from a YAML config file."""
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    data_args = _dataclass_from_dict(EvalDataArguments, config.get('data'))
    model_args = _dataclass_from_dict(EvalModelArguments, config.get('model'))
    gen_args = _dataclass_from_dict(EvalGenerationArguments, config.get('generation'))
    strategy_args = _dataclass_from_dict(EvalStrategyArguments, config.get('strategy'))
    
    return EvalRuntimeConfig(
        data_args=data_args,
        model_args=model_args,
        gen_args=gen_args,
        strategy_args=strategy_args,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        seed=seed
    )
