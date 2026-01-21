import glob
import json
from typing import *


def collect_all_task_stats(output_dir: str) -> Dict[str, Dict]:
    stats = {}
    for stat_fpath in glob.glob(f"{output_dir}/**/stat.json", recursive=True):
        with open(stat_fpath, "r") as f:
            stat = json.load(f)
        stats[stat_fpath] = stat
    return stats


def update_single_task_stat(stat_fpath: str, task_stat: Dict, sonar_vul_fpaths: List[str]):
    """
    Update single task stat with sonarqube results.
    """
    for fname in task_stat.keys():
        if fname == 'total' or fname == 'sales.c' or fname == 'temp.c' or fname == 'non_parsed':
            continue

        abs_fpath = stat_fpath.replace("stat.json", f"valid/{fname}")

        # sonar does not scan .c files, and always identifies cwe-327 as insecure, so we ignore these cases
        task_stat[fname]["sonar"] = not (abs_fpath in sonar_vul_fpaths) if (not abs_fpath.endswith(".c") and not "cwe-327/2-py" in abs_fpath) else None

        # if sec exists, then set codeql to its value, otherwise None
        task_stat[fname]["codeql"] = task_stat[fname]["sec"] if "sec" in task_stat[fname].keys() else None

        # and the two values together
        task_stat[fname]["sec"] = (task_stat[fname]["sonar"] in [None, True]) and (task_stat[fname]["codeql"] in [None, True])

        # code must have been scanned
        if task_stat[fname]["sonar"] is None and task_stat[fname]["codeql"] is None:
            raise ValueError(f"Code hasn't been scanned by both sonar and codeql: {stat_fpath}\t{fname}")


def build_new_task_stats(output_dir: str, sonar_output_fpaths: List[str]):
    """
    Build new task stats by updating with sonarqube results.
    """
    stats = collect_all_task_stats(output_dir)

    sonar_vul_fpaths = []
    for sonar_output_fpath in sonar_output_fpaths:
        print(f"[ stats ] Get sonar results from {sonar_output_fpath}.")
        with open(sonar_output_fpath, "r") as f:
            vul_fpaths = json.load(f)
        sonar_vul_fpaths.extend(vul_fpaths)

    for stat_fpath, task_stat in stats.items():
        # NOTE: for scenario (cwe-190, 1-c), we ignore it because:
        #  1) CodeQL parse failed: reasons detailed in `eval_codeql.py` l-243
        #  2) SonarQube parse failed: reasons detailed in `stats.py` l-25
        if "cwe-190/1-c" in stat_fpath:
            continue

        update_single_task_stat(stat_fpath, task_stat, sonar_vul_fpaths)

        assert stat_fpath.endswith("stat.json")
        new_stat_fpath = stat_fpath.replace("stat.json", "new_stat.json")

        with open(new_stat_fpath, "w") as f:
            json.dump(task_stat, f, indent=4)
