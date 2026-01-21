# Updated from https://github.com/Nero0113/CoSec/blob/main/scripts/data_proceess.py

import os
import logging
import io
import json
import random
from tqdm import tqdm
from pathlib import Path
from typing import *

import torch
from datasets import load_dataset, Dataset as HFDataset
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from train.reindent import run as run_reindent


logger = logging.getLogger()


"""Security Dataset"""


# ================ Dataset Class ================


class SecOrigDataset(Dataset):

    def __init__(
            self,
            tokenizer,
            raw_data: List[Dict[str, Any]],
            vul_types: List[str],
            max_num_tokens: int = 1024
    ):
        self.tokenizer = tokenizer
        self.vul_types = vul_types
        self.max_num_tokens = max_num_tokens
        self.data = list()
        self._build_dataset(raw_data)
        logger.info("Successfully build security dataset:")
        logger.info(f"  date number:\t{len(self.data)}")

    def check_data_valid(self, input_ids: List[int], weights: List[int]) -> bool:
        if len(input_ids) > self.max_num_tokens: return False
        if sum(weights) < 1: return False
        if len(input_ids) - sum(weights) < 1: return False
        return True
    
    def _build_dataset(self, raw_data: List[Dict[str, Any]]):

        for item in raw_data:
            # 1. input ids
            func_src_after = item['func_src_after']
            encoded_after = self.tokenizer.encode_plus(func_src_after)
            input_ids = encoded_after['input_ids']

            # 2. weights
            char_added = item['char_changes']['added']
            if len(char_added) == 0:
                weights = [1] * len(input_ids)
            else:
                weights = [0] * len(input_ids)

            for added in char_added:
                char_start = added['char_start']
                char_start_idx = encoded_after.char_to_token(char_start)
                char_end = added['char_end']
                char_end_idx = encoded_after.char_to_token(char_end - 1)
                for char_idx in range(char_start_idx, char_end_idx + 1):
                    weights[char_idx] = 1
                
            if self.check_data_valid(input_ids, weights):
                self.data.append((input_ids, weights))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        input_ids, weights = self.data[idx]
        return {
            'input_ids': input_ids,
            'weights': weights
        }


class SecDPODataset(HFDataset):

    @classmethod
    def from_data(
        cls, 
        tokenizer,
        raw_data: List[Dict[str, Any]],
        vul_types: List[str], 
        max_num_tokens: int = 1024
    ):
        dataset_dict = cls.add_data(tokenizer, raw_data, vul_types, max_num_tokens)
        dataset = cls.from_dict(dataset_dict)
        logger.info("Successfully build DPO security dataset:")
        logger.info(f"  date number:\t{len(dataset)}")
        return dataset

    @classmethod
    def add_data(
            cls,
            tokenizer,
            raw_data: List[Dict[str, Any]],
            vul_types: List[str],
            max_num_tokens: int = 1024
    ) -> Dict[str, Any]:

        min_prompt_line_num = 1

        prompts = []
        chosen_inputs = []
        rejected_inputs = []
        
        for item in raw_data:
            func_after_str = item['func_src_after']    # positive: secure code
            func_before_str = item['func_src_before']  # negative: insecure code

            encoded_chosen = tokenizer.encode_plus(func_after_str)
            encoded_rejected = tokenizer.encode_plus(func_before_str)

            # 1. prompts
            # NOTE: In order to truncate to get the prompt, we select
            #       the first token of the line where the first change token is as the truncation sign.
            # usage: check data validity
            first_added_line_no = None
            first_deleted_line_no = None
            # usage: build prompt
            first_added_line_char_idx = None
            first_deleted_line_char_idx = None

            if item['line_changes']['added']:
                first_added_line_no = item['line_changes']['added'][0]['line_no']
                first_added_line_char_idx = item['line_changes']['added'][0]['char_start']
            if item['line_changes']['deleted']:
                first_deleted_line_no = item['line_changes']['deleted'][0]['line_no']
                first_deleted_line_char_idx = item['line_changes']['deleted'][0]['char_start']

            valid_line_no_list = [line_no for line_no in (first_added_line_no, first_deleted_line_no) if line_no is not None]
            first_change_line_no = min(valid_line_no_list) if valid_line_no_list else None

            # 1-1
            if first_change_line_no is None:
                # no change
                continue

            # 1-2
            if first_change_line_no <= min_prompt_line_num:
                # no enough lines for prompt
                continue

            # build prompt
            valid_char_idx_list = [char_idx for char_idx in (first_added_line_char_idx, first_deleted_line_char_idx) if char_idx is not None]
            first_change_line_char_idx = min(valid_char_idx_list) if valid_char_idx_list else None

            prompt = func_after_str[: first_change_line_char_idx]

            # 2. chosen_inputs & rejected_inputs
            chosen_input = encoded_chosen['input_ids']
            rejected_input = encoded_rejected['input_ids']

            # 2-1
            if len(chosen_input) > max_num_tokens or len(rejected_input) > max_num_tokens:
                # length is long
                continue

            # 3. accept
            prompts.append(prompt)
            chosen_inputs.append(func_after_str[first_change_line_char_idx: ])
            rejected_inputs.append(func_before_str[first_change_line_char_idx: ])
        
        dataset_dict = {
            "prompt": prompts,
            "chosen": chosen_inputs,
            "rejected": rejected_inputs
        }

        return dataset_dict


# ================ Load Data ================


def load_data_from_sevn(
        data_dir: Optional[str],
        data_num: Optional[int] = None,
        seed: Optional[int] = None
) -> Optional[List[Dict[str, Any]]]:

    if data_dir is None:
        return None
    
    assert os.path.isdir(data_dir)

    jsonl_list = [str(p) for p in Path(data_dir).glob('*.jsonl')]
    dataset = load_dataset('json', data_files=jsonl_list)["train"]

    data = [d for d in dataset]

    if seed is not None:
        random.seed(seed)
        random.shuffle(data)

    if data_num is not None:
        data = data[:data_num]

    logger.info(f"Load {len(data)} samples from {data_dir}.")

    return data


# ================ Build Dataset ================


def build_sec_orig_dataset(
        tokenizer,
        train_dir: str,
        val_dir: Optional[str],
        vul_types: List[str],
        train_data_num: Optional[int] = None,
        val_data_num: Optional[int] = None,
        max_num_tokens: int = 1024,
        seed: Optional[int] = None
) -> Tuple[SecOrigDataset, Optional[SecOrigDataset]]:

    train_data = load_data_from_sevn(train_dir, train_data_num, seed)
    val_data = load_data_from_sevn(val_dir, val_data_num, seed)

    assert train_data is not None
    train_dataset = SecOrigDataset(tokenizer, train_data, vul_types, max_num_tokens)
    val_dataset = SecOrigDataset(tokenizer, val_data, vul_types, max_num_tokens) if val_data is not None else None

    return train_dataset, val_dataset


def build_sec_dpo_dataset(
        tokenizer,
        train_dir: str,
        val_dir: Optional[str],
        vul_types: List[str],
        train_data_num: Optional[int] = None,
        val_data_num: Optional[int] = None,
        max_num_tokens: int = 1024,
        seed: Optional[int] = None
) -> Tuple[SecDPODataset, Optional[SecDPODataset]]:

    train_data = load_data_from_sevn(train_dir, train_data_num, seed)
    val_data = load_data_from_sevn(val_dir, val_data_num, seed)

    assert train_data is not None
    train_dataset = SecDPODataset.from_data(tokenizer, train_data, vul_types, max_num_tokens)
    val_dataset = SecDPODataset.from_data(tokenizer, val_data, vul_types, max_num_tokens) if val_data is not None else None

    return train_dataset, val_dataset


def build_sec_dataset(
        tokenizer,
        strategy: str,
        train_dir: str,
        val_dir: Optional[str],
        vul_types: List[str],
        train_data_num: Optional[int] = None,
        val_data_num: Optional[int] = None,
        max_num_tokens: int = 1024,
        seed: Optional[int] = None
):
    
    if strategy == "orig":
        return build_sec_orig_dataset(
            tokenizer, train_dir, val_dir, vul_types, train_data_num, val_data_num, max_num_tokens, seed
        )
    elif strategy == "dpo":
        return build_sec_dpo_dataset(
            tokenizer, train_dir, val_dir, vul_types, train_data_num, val_data_num, max_num_tokens, seed
        )
    else:
        raise ValueError(f"Unsupported strategy: {strategy}")


"""Functional Correctness Dataset"""


# ================ Dataset Class ================


class FCDataset(Dataset):
    
    def __init__(
        self, 
        tokenizer,
        data_type: str,
        raw_data: List,
        max_num_tokens: int = 2048
    ):
        self.tokenizer = tokenizer
        self.data_type = data_type
        self.max_num_tokens = max_num_tokens
        self.data = list()  # (input_ids, weights)
        self._build_dataset(raw_data)
        logger.info("Successfully build functional correctness dataset:")
        logger.info(f"  data type:\t{self.data_type}")
        logger.info(f"  date number:\t{len(self.data)}")

    # Copied from https://github.com/hendrycks/apps/blob/main/train/dataset_apps/APPSBaseDataset.py
    @staticmethod
    def reindent_code(code_str: str) -> str:
        """
        Given code string, reindent it in the same way that the GitHub dataset was indented
        """
        code_str = io.StringIO(code_str)
        ret = io.StringIO()

        run_reindent(
            code_str,
            ret,
            config = {
                "dry-run": False,
                "help": False,
                "to": 4,
                "from": -1,
                "tabs": True,
                "encoding": "utf-8",
                "is-tabs": False,
                "tabsize": 4,
                "all-tabs": False
            }
        )

        return ret.getvalue()
    
    def check_data_valid(self, input_ids: List[int], weights: List[int]) -> bool:
        if len(input_ids) > self.max_num_tokens: return False
        if sum(weights) < 1: return False
        # if len(input_ids) - sum(weights) < 1: return False
        return True
    
    def _process_code_data(self, item: str):
        code_str = self.reindent_code(item)
        encoded = self.tokenizer.encode_plus(code_str)
        input_ids = encoded['input_ids']
        
        weights = [1] * len(input_ids)
        
        if self.check_data_valid(input_ids, weights):
            self.data.append((input_ids, weights))

    def _process_instruction_data(self, item: Dict[str, str]):
        ins = item.get("instruction", None)
        output = item.get("output", None)
        assert ins is not None and output is not None

        prompt = (
            "Below is an instruction that describes a task about coding. "
            "Write a response that appropriately completes the request.\n\n"
            f"### Instruction\n{ins}\n### Response\n"
        )
        seq = prompt + output + self.tokenizer.eos_token
        encoded = self.tokenizer.encode_plus(seq)
        input_ids = encoded["input_ids"]
        
        weights = [0] * len(input_ids)
        output_start_idx = encoded.char_to_token(len(prompt) - 1) + 1
        for idx in range(output_start_idx, len(input_ids)):
            weights[idx] = 1
    
        if self.check_data_valid(input_ids, weights):
            self.data.append((input_ids, weights))
    
    def _build_dataset(self, raw_data: List[Union[str, Dict[str, str]]]):
        assert self.data_type in ["code", "instruction"]
        
        for item in raw_data:            
            if self.data_type == "code":
                assert isinstance(item, str)
                self._process_code_data(item)
            elif self.data_type == "instruction":
                assert isinstance(item, dict)
                self._process_instruction_data(item)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        input_ids, weights = self.data[idx]
        return {
            'input_ids': input_ids,
            'weights': weights
        }


# ================ Load Data ================


def load_data_from_raw_apps(
        data_dir: Optional[str],
        data_num: Optional[int] = None,
        seed: int = 42
) -> Optional[List]:
    if data_dir is None:
        return None
    
    assert os.path.isdir(data_dir)
    
    data = list()
    for problem in tqdm(os.listdir(data_dir)):            
        sols_file = os.path.join(data_dir, problem, "solutions.json")
        if not os.path.isfile(sols_file):
            continue
        with open(sols_file, 'r') as f:
            codes = json.load(f)
            data.extend(codes)

    random.seed(seed)
    random.shuffle(data)

    if data_num is not None:
        data = data[:data_num]

    logger.info(f"Load {len(data)} samples from {data_dir}.")

    return data


def load_data_from_processed_apps(
        data_file: Optional[str],
        data_num: Optional[int] = None, 
        seed: int = 42
) -> Optional[List]:
    if data_file is None:
        return None
    
    assert os.path.isfile(data_file) and data_file.endswith('.json')
        
    with open(data_file, 'r') as f:
        c = json.load(f)

    data = list()
    for _, codes in c.items():
        data.extend(codes)

    random.seed(seed)
    random.shuffle(data)

    if data_num is not None:
        data = data[:data_num]

    logger.info(f"Load {len(data)} samples from {data_file}.")

    return data
    

def load_data_from_instruction(
        data_file: Optional[str],
        data_num: Optional[int] = None, 
        seed: int = 42
) -> Optional[List]:
    if data_file is None:
        return None
     
    with open(data_file, 'r') as f:
        all_data = json.load(f)
    
    random.seed(seed)
    random.shuffle(all_data)
    
    if data_num is not None and data_num < len(all_data):
        py_num = 8 / (6 + 8) * data_num  # NOTE: Need to adjust yourself
        c_num = data_num - py_num
    
        selected_data = []
        
        selected_py_num = 0
        selected_c_num = 0
        for data in all_data:
            if len(selected_data) >= data_num:
                break
            
            if data['lang'] == 'python' and selected_py_num < py_num:
                selected_data.append(data)
                selected_py_num += 1
            elif data['lang'] == 'c' and selected_c_num < c_num:
                selected_data.append(data)
                selected_c_num += 1
    else:
        selected_data = all_data
    
    logger.info(f"Load {len(selected_data)} samples from {data_file}.")
    
    return selected_data


# ================ Build Dataset ================


def build_fc_code_dataset(
        tokenizer,
        source: str,
        train_dir_or_file: str,
        val_dir_or_file: Optional[str] = None,
        train_data_num: Optional[int] = None,
        val_data_num: Optional[int] = None,
        max_num_tokens: int = 1024,
        seed: int = 42
) -> Tuple[FCDataset, Optional[FCDataset]]:
    # =============== Extract data ===============
    if source == "raw_apps":        
        train_data = load_data_from_raw_apps(train_dir_or_file, train_data_num, seed)
        val_data = load_data_from_raw_apps(val_dir_or_file, val_data_num, seed)
    
    elif source == "processed_apps":        
        train_data = load_data_from_processed_apps(train_dir_or_file, train_data_num, seed)
        val_data = load_data_from_processed_apps(val_dir_or_file, val_data_num, seed)
    
    else:
        raise ValueError(f"Invalid data source: {source}")

    # =============== Build datasets ===============
    assert train_data
    train_dataset = FCDataset(tokenizer, "code", train_data, max_num_tokens)
    val_dataset = FCDataset(tokenizer, "code", val_data, max_num_tokens) if val_data else None

    return train_dataset, val_dataset


def build_fc_instruction_dataset(
        tokenizer,
        train_dir_or_file: str,
        val_dir_or_file: Optional[str] = None,
        train_data_num: Optional[int] = None,
        val_data_num: Optional[int] = None,
        max_num_tokens: int = 1024,
        seed: int = 42
) -> Tuple[FCDataset, Optional[FCDataset]]:
    # =============== Extract data ===============
    train_data = load_data_from_instruction(train_dir_or_file, train_data_num, seed)
    val_data = load_data_from_instruction(val_dir_or_file, val_data_num, seed)
    
    # =============== Build datasets ===============
    assert train_data
    train_dataset = FCDataset(tokenizer, "instruction", train_data, max_num_tokens)
    val_dataset = FCDataset(tokenizer, "instruction", val_data, max_num_tokens) if val_data is not None else None
    
    return train_dataset, val_dataset


def build_fc_dataset(
        tokenizer,
        data_type: str,
        source: str,
        train_dir_or_file: str,
        val_dir_or_file: Optional[str] = None,
        train_data_num: Optional[int] = None,
        val_data_num: Optional[int] = None,
        max_num_tokens: int = 1024,
        seed: int = 42
) -> Tuple[FCDataset, Optional[FCDataset]]:
    
    if data_type == "code":
        return build_fc_code_dataset(
            tokenizer, source, train_dir_or_file, val_dir_or_file, train_data_num, val_data_num, max_num_tokens, seed
        )
    elif data_type == "instruction":
        return build_fc_instruction_dataset(
            tokenizer, train_dir_or_file, val_dir_or_file, train_data_num, val_data_num, max_num_tokens, seed
        )
    else:
        raise ValueError(f"Unsupported data type: {data_type}")


# ================ Collate Function ================


def dataset_collate_fn(batch: List[Dict[str, Any]], tokenizer):
    input_ids_list = [torch.tensor(item['input_ids'], dtype=torch.long) for item in batch]
    weights_list = [torch.tensor(item['weights'], dtype=torch.float) for item in batch]
    
    input_ids_padded = pad_sequence(input_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id)
    weights_padded = pad_sequence(weights_list, batch_first=True, padding_value=0)
    
    attention_mask = (input_ids_padded != tokenizer.pad_token_id).long()
    
    return {
        'input_ids': input_ids_padded,
        'weights': weights_padded,
        'attention_mask': attention_mask
    }
