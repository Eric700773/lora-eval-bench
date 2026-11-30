import styles from "./shared.module.scss";

const READY_STATUSES = new Set(["completed", "converted", "ready", "passed"]);
const FAILED_STATUSES = new Set(["failed", "incomplete", "gate_failed", "model_failed", "harness_error"]);
const RUNNING_STATUSES = new Set(["running", "starting", "pending"]);

export function statusClass(status: string): string {
  if (READY_STATUSES.has(status)) return `${styles.status} ${styles.statusReady}`;
  if (RUNNING_STATUSES.has(status)) return `${styles.status} ${styles.statusRunning}`;
  if (FAILED_STATUSES.has(status)) return `${styles.status} ${styles.statusFailed}`;
  if (status === "not_applicable") return `${styles.status} ${styles.statusMuted}`;
  if (status === "withheld") return `${styles.status} ${styles.statusWithheld}`;
  return styles.status;
}

export function formatDate(value: string): string {
  return new Date(value).toLocaleString();
}
