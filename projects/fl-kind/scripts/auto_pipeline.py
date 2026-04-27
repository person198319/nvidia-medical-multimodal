#!/usr/bin/env python3
"""
FL 自動 pipeline: 提交 Job A -> 等完成 -> 提交 Job B -> 等完成
"""
import time
import datetime
import sys

LOG_FILE = "/tmp/pipeline.log"

def log(msg):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")

def get_session():
    from nvflare.fuel.flare_api.flare_api import new_secure_session
    return new_secure_session("admin@nvidia.com", "/tmp/admin_kit", timeout=30.0)

def wait_for_job(job_id, label, poll_sec=300):
    """Poll until job is FINISHED or FAILED. Return True if finished OK."""
    start = time.time()
    while True:
        try:
            sess = get_session()
            jobs = sess.list_jobs()
            sess.close()
            status = "UNKNOWN"
            for j in jobs:
                if j.get("job_id") == job_id or j.get("id") == job_id:
                    status = j.get("status", "UNKNOWN")
                    break
            elapsed = int(time.time() - start)
            h, m = divmod(elapsed // 60, 60)
            log(f"{label} [{job_id[:8]}] status={status}  elapsed={h}h{m:02d}m")
            if status in ("FINISHED",):
                return True
            if status in ("FAILED", "ABORTED", "ERROR"):
                log(f"ERROR: {label} ended with status={status}")
                return False
        except Exception as e:
            log(f"poll error: {e}")
        time.sleep(poll_sec)

def main():
    # Submit Job A
    log("=== Submitting Job A (5ep x 20 rounds) ===")
    try:
        sess = get_session()
        job_a_id = sess.submit_job("/tmp/fl_jobs_v2/ct_seg_strat_a")
        sess.close()
        log(f"Job A submitted: {job_a_id}")
    except Exception as e:
        log(f"FATAL: Failed to submit Job A: {e}")
        sys.exit(1)

    # Wait for clients to see Job A
    time.sleep(30)

    # Wait for Job A
    ok_a = wait_for_job(job_a_id, "Job-A", poll_sec=300)
    if not ok_a:
        log("Job A failed -- aborting pipeline")
        sys.exit(1)

    log("=== Job A DONE -- submitting Job B (1ep x 100 rounds) ===")

    # Submit Job B
    try:
        sess = get_session()
        job_b_id = sess.submit_job("/tmp/fl_jobs_v2/ct_seg_strat_b")
        sess.close()
        log(f"Job B submitted: {job_b_id}")
    except Exception as e:
        log(f"FATAL: Failed to submit Job B: {e}")
        sys.exit(1)

    time.sleep(30)

    # Wait for Job B
    ok_b = wait_for_job(job_b_id, "Job-B", poll_sec=300)
    if ok_b:
        log("=== PIPELINE COMPLETE: Both jobs finished ===")
    else:
        log("Job B failed")
        sys.exit(1)

if __name__ == "__main__":
    open(LOG_FILE, "w").close()
    log("Pipeline script starting (submit A -> wait -> submit B -> wait)")
    main()
