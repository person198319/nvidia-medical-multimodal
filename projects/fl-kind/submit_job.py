"""Submit Phase 7 FL job via NVFlare admin API."""
import warnings
import json
import os
import sys

warnings.filterwarnings("ignore")

ADMIN_DIR = "/mnt/e/claude/fl-kind/provision_workspace/fl_project/prod_00/admin@nvidia.com"
STARTUP_DIR = os.path.join(ADMIN_DIR, "startup")
JOB_DIR = "/mnt/e/claude/nvidia-medical-stack/projects/chest-xray-report/fl/jobs/chest_xray_report_fl"
TRANSFER_DIR = os.path.join(ADMIN_DIR, "transfer")

os.makedirs(TRANSFER_DIR, exist_ok=True)

# Load admin config from fed_admin.json
with open(os.path.join(STARTUP_DIR, "fed_admin.json")) as f:
    fed_admin = json.load(f)

admin_cfg = fed_admin["admin"]

# Build admin_config dict expected by FLAdminAPI
admin_config = {
    "project_name": admin_cfg["project_name"],
    "server_identity": admin_cfg["server_identity"],
    "host": admin_cfg["host"],
    "port": admin_cfg["port"],
    "connection_security": admin_cfg["connection_security"],
    "uid_source": admin_cfg["uid_source"],
    "with_file_transfer": admin_cfg["with_file_transfer"],
    "upload_dir": os.path.join(ADMIN_DIR, admin_cfg["upload_dir"]),
    "download_dir": os.path.join(ADMIN_DIR, admin_cfg["download_dir"]),
    "client_key": os.path.join(STARTUP_DIR, admin_cfg["client_key"]),
    "client_cert": os.path.join(STARTUP_DIR, admin_cfg["client_cert"]),
    "ca_cert": os.path.join(STARTUP_DIR, admin_cfg["ca_cert"]),
}

print(f"Connecting to {admin_config['host']}:{admin_config['port']}")
print(f"Job: {JOB_DIR}")

from nvflare.fuel.hci.client.fl_admin_api import FLAdminAPI

api = FLAdminAPI(
    user_name="admin@nvidia.com",
    admin_config=admin_config,
    upload_dir=admin_config["upload_dir"],
    download_dir=admin_config["download_dir"],
)

print("Submitting job...")
resp = api.submit_job(JOB_DIR)
print("Response:", resp)
