import os

from preprocessing.tables import CPU_ANNOTATIONS, CPU_OUT, CPU_RAW

RAW, PREP = CPU_RAW, CPU_OUT
AUDIT, STAGING, MASTER, EVALUATION = PREP / "audit", PREP / "staging", PREP / "master", PREP / "evaluation"

COMPUTE_COMPONENTS = ["zen4", "h100"]
TZ_MARKER = RAW / "slurm_accounting" / "timezone.txt"
ACCOUNTING_TZ = TZ_MARKER.read_text().strip() if TZ_MARKER.exists() else "America/Chicago"
DUCKDB_THREADS = int(os.getenv("DRIFT_THREADS", "32"))
DUCKDB_MEMORY = os.getenv("DRIFT_MEMORY", "200GB")

# Telemetry tables that enter the masters. compositetemperature is left out because it reports only every 30 minutes.
SHARED_METRICS = ["cpupower", "cpuusage", "rpmreading", "systeminputpower", "systemoutputpower", "systempowerconsumption",
                  "temperaturereading", "totalcpupower", "totalfanpower", "totalmemorypower", "totalstoragepower"]
MASTER_METRICS = {
    "zen4": SHARED_METRICS,
    "h100": sorted(SHARED_METRICS + ["drampwr", "gpumemoryusage", "gpuusage", "memoryusage", "powerconsumption"]),
}
NODE_GPUS = {"zen4": 0, "h100": 4}
# The in-row cooler in front of each rack. irc-96-5 serves racks 96 and 97.
RACK_IRC = {91: "irc-91-5", 92: "irc-92-5", 93: "irc-93-3", 94: "irc-94-5", 95: "irc-95-3", 96: "irc-96-5", 97: "irc-96-5"}

# Readings outside these bounds are physically impossible or sentinel codes and become missing.
ENVELOPES = {"temperaturereading": (1, 150), "rpmreading": (0, 40000), **{m: (0, 100) for m in ("cpuusage", "memoryusage", "gpuusage", "gpumemoryusage")},
             **{m: (0, None) for m in ("drampwr", "powerconsumption", "cpupower", "totalcpupower", "totalfanpower", "totalmemorypower", "totalstoragepower",
                                       "systeminputpower", "systemoutputpower", "systempowerconsumption")}}
MIN_CHANNEL_ROWS = 1000
SLURM_METRIC_TABLES = ["cpu_load", "memory_used", "memoryusage"]

# The analysis window, Jan 1 to Oct 1 2026, end exclusive.
WINDOW = ("2026-01-01 00:00:00+00", "2026-10-01 00:00:00+00")
# The reference period runs until the first shutdown drain, just before 23.00 UTC on Feb 14 2026.
REFERENCE_WINDOW = ("2026-01-01 00:00:00+00", "2026-02-14 22:59:00+00")
# Months before this date fix the detector's channel set. Later months are reported but cannot change it.
CHANNEL_CONTRACT_END = "2026-08-01"
# Hand-curated inputs, the live fault campaign logs and the operator facility events.
FAULT_CAMPAIGN = CPU_ANNOTATIONS / "fault_campaign.csv"
OPERATOR_EVENTS = CPU_ANNOTATIONS / "operator_events.csv"
