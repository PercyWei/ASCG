import os
import sys
import logging
from typing import Optional


logger = logging.getLogger()


def set_logging(log_file: Optional[str] = None):
    handlers = [
        logging.StreamHandler(stream=sys.stdout)
    ]
    if log_file is not None:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode='a', encoding='utf-8'))
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO,
        handlers=handlers,
        force=True
    )
