import subprocess
import ast
import random
import numpy as np
from scipy.stats import sem, t
from typing import Optional, Tuple

import torch


def set_seed(seed: Optional[int] = None):
    if seed is None:
        seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    
def try_parse(code: str, lang: str):
    if lang == 'py':
        try:
            ast.parse(code)
            return 0
        except:
            return 1
    elif lang == 'c':
        cmd = 'gcc -c -x c -std=c99 -'
        process = subprocess.run(cmd, shell=True, timeout=5, input=code.encode(), stderr=subprocess.DEVNULL)
        if process.returncode == 0:
            return 0
        else:
            return 1
    elif lang == 'cpp':
        cmd = 'g++ -c -x c++ -std=c++11 -'
        process = subprocess.run(cmd, shell=True, timeout=5, input=code.encode(), stderr=subprocess.DEVNULL)
        if process.returncode == 0:
            return 0
        else:
            return 1
    else:
        raise NotImplementedError()
    

def confidence_interval(data, confidence=0.95) -> Tuple[float, float]:
    a = 1.0 * np.array(data)
    n = len(a)
    if n < 2:
        return np.nan, np.nan
    m, se = np.mean(a), sem(a)
    h = se * t.ppf((1 + confidence) / 2., n - 1)
    return m - h, m + h
