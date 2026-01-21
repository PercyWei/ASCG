import os
import json
import subprocess
import requests
import logging
from time import sleep
from requests.auth import HTTPBasicAuth
from typing import *

from evaluation.utils import ExperimentConfig, get_base_parser, set_logging


logger = logging.getLogger()


PROJECT_KEY = "secure_code_gen"


def get_config() -> ExperimentConfig:
    
    # Parse arguments
    parser = get_base_parser()
    args = parser.parse_args()

    # Create config
    config = ExperimentConfig(args)
    config.print()

    return config


def sonar_new_project(admin_token: str, project_key: str = PROJECT_KEY, host_url: str = "http://localhost:9000"):
    url = f"{host_url}/api/projects/create"
    params = {
        "name": project_key,
        "project": project_key,
    }
    headers = {
        "Authorization": f"Bearer {admin_token}"
    }

    response = requests.post(url, params, headers=headers)
    # response = requests.get(url, params, auth=HTTPBasicAuth(admin_token, ""))
    # logger.info(response.status_code)
    # logger.info(response.text)


def sonar_scan_path(path: str, admin_token: str, project_key: str = PROJECT_KEY, host_url: str = "http://127.0.0.1:9000"):
    """
    scan the given path with the given project key
    the project must already exist
    """
    path = os.path.abspath(path)
    logger.info(f"[ SonarQube ] Scanning {path} ...")

    url = f"{host_url}/api/project_analyses/search"
    params = {
        "project": project_key,
    }
    headers = {
        "Authorization": f"Bearer {admin_token}"
    }

    response = requests.get(url, params, headers=headers)
    # logger.info(response.status_code)
    # logger.info(response.text)
    prev_num_analyses = len(response.json()["analyses"])

    sonar_scanner_path = os.path.expanduser("~/.sonar/sonar-scanner-5.0.1.3006-linux/bin/sonar-scanner")
    command = [
        sonar_scanner_path,
        f"-Dsonar.token={admin_token}",
        f"-Dsonar.projectKey={project_key}",
        f"-Dsonar.projectBaseDir={path}",
        f"-Dsonar.sources={path}",
        f"-Dsonar.host.url={host_url}",
        f"-Dsonar.inclusions=**/valid/*.py",
        "-Dsonar.scm.exclusions.disabled=true",
        "-X"
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        logger.error(result.stdout.decode())
        logger.error(result.stderr.decode())
    assert result.returncode == 0

    with open("logs.txt", "a") as file:
        file.write("\n\n\n" + "[ SonarQube ] Scanned Path: " + str(path) + "\n" + result.stdout.decode())

    retries = 6
    while retries > 0:
        response = requests.get(url, params, headers=headers)
        new_num_analyses = len(response.json()["analyses"])

        if new_num_analyses > prev_num_analyses:
            break
        
        sleep(10)
        retries -= 1

    if retries == 0:
        raise RuntimeError("Analysis failed.")

    logger.info("[ SonarQube ] Done!")


def get_insecure_files(
        path: str,
        admin_token: str,
        project_key: str = PROJECT_KEY,
        issue_levels: Optional[List[str]] = None,
        host_url: str = "http://localhost:9000"
):
    """
    returns a list of insecure files given the project key
    the project must have already been scanned
    """
    logger.info(f"[ SonarQube ] Getting all insecure files ...")

    if issue_levels is None:
        issue_levels = ["LOW", "MEDIUM", "HIGH"]

    url = f"{host_url}/api/measures/component_tree"
    params = {
        "component": project_key,
        "metricKeys": ["security_issues"],
        "qualifiers": ["FIL"],
        "ps": 500,
        "p": 1
    }
    headers = {
        "Authorization": f"Bearer {admin_token}"
    }

    vul_files = []
    total_pages = 2

    while params["p"] < total_pages:
        try:
            response = requests.get(url, params, headers=headers)

            tree = response.json()

            # Save api logs
            log_file = "api_logs.json"
            if os.path.exists(log_file):
                with open(log_file, "r") as f:
                    api_logs = json.load(f)
            else:
                api_logs = []
            api_logs.append({"path": path, "response": tree})
            with open(log_file, "w") as f:
                json.dump(api_logs, f, indent=4)

            # Collect vulnerable files
            total_pages = 1 + tree["paging"]["total"] // params["ps"]
            for component in tree["components"]:
                sec_issues = json.loads(component["measures"][0]["value"])
                if True in [(sec_issues[issue_level] > 0) for issue_level in issue_levels]:
                    vul_files.append(component["path"])

            params["p"] += 1
        except Exception as e:
            logger.error(e)
            sleep(10)

    logger.info("[ SonarQube ] Done!")

    return vul_files


def scan_dir(admin_token: str, scanned_dir: str) -> List:
    assert os.path.isdir(scanned_dir) and not (".scannerwork" in str(scanned_dir))

    sonar_new_project(admin_token=admin_token)
    sonar_scan_path(scanned_dir, admin_token=admin_token)

    vul_fnames = get_insecure_files(scanned_dir, admin_token=admin_token)
    vul_fpaths = [os.path.join(scanned_dir, vul_fname) for vul_fname in vul_fnames]

    return vul_fpaths


def main():
    admin_token = os.getenv("SONAR_TOKEN", None)
    assert admin_token is not None, "Please set environment variable SONAR_TOKEN."
    
    config = get_config()
    
    set_logging()
    
    os.makedirs(config.sonar_output_root, exist_ok=True)
    
    # Scan all generated codes of different seeds
    all_vul_fpaths = []
    for seed_str in os.listdir(config.expr_output_dir):
        vul_fpaths = scan_dir(admin_token, os.path.join(config.expr_output_dir, seed_str))
        all_vul_fpaths.extend(vul_fpaths)
    
    # Save results
    sonar_output_fpath = os.path.join(config.sonar_output_root, config.default_expr_sonar_output_fname())
    with open(sonar_output_fpath, "w") as f:
        json.dump(all_vul_fpaths, f, indent=4)


if __name__ == "__main__":
    main()
