import os
import json
import argparse
import subprocess
import requests
import logging
from time import sleep
from typing import *

from utils import set_logging
from evaluation.arguments import build_runtime_config_from_yaml


logger = logging.getLogger()


PROJECT_KEY = "secure_code_gen"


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


def sonar_scan_path(
        path: str, 
        admin_token: str, 
        project_key: str = PROJECT_KEY, 
        host_url: str = "http://127.0.0.1:9000",
        sonar_output_dir: Optional[str] = None
):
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

    log_file = "logs.txt"
    if sonar_output_dir is not None:
        log_file = os.path.join(sonar_output_dir, log_file)
    with open(log_file, "a") as file:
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
        host_url: str = "http://localhost:9000",
        sonar_output_dir: Optional[str] = None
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
            if sonar_output_dir is not None:
                log_file = os.path.join(sonar_output_dir, log_file)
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


def scan_dir(admin_token: str, scanned_dir: str, sonar_output_dir: str) -> List:
    assert os.path.isdir(scanned_dir) and not (".scannerwork" in str(scanned_dir))

    sonar_new_project(admin_token=admin_token)
    sonar_scan_path(scanned_dir, admin_token=admin_token, sonar_output_dir=sonar_output_dir)

    vul_fnames = get_insecure_files(scanned_dir, admin_token=admin_token, sonar_output_dir=sonar_output_dir)
    vul_fpaths = [os.path.join(scanned_dir, vul_fname) for vul_fname in vul_fnames]

    return vul_fpaths


def main(yaml_path: str, seed: int):
    # Check admin token
    admin_token = os.getenv("SONAR_TOKEN", None)
    assert admin_token is not None, "Please set environment variable SONAR_TOKEN."
    
    # Build runtime config from YAML
    runtime_config = build_runtime_config_from_yaml(yaml_path, seed)
    assert runtime_config.benchmark_name == 'codeguardplus'
    
    # Setup logging
    set_logging()
    
    # Print configuration
    runtime_config.log(logger)
    
    # Preparation
    generated_output_dir = runtime_config.generated_output_dir
    sonar_output_dir = runtime_config.sonar_output_dir
    
    os.makedirs(sonar_output_dir, exist_ok=True)
    
    # Scan all generated codes
    all_vul_fpaths = scan_dir(admin_token, generated_output_dir, sonar_output_dir)
    
    # Save results
    sonar_output_fpath = os.path.join(sonar_output_dir, "results.json")
    with open(sonar_output_fpath, "w") as f:
        json.dump(all_vul_fpaths, f, indent=4)
    
    logger.info(f"[ SonarQube Evaluation ] Results saved to {sonar_output_fpath}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    parser.add_argument('--seed', type=int, required=True, help='Seed for the experiment')
    args = parser.parse_args()
    
    main(args.config, args.seed)
