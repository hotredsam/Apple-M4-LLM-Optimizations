#!/usr/bin/env python3
"""Capture machine specs and REFUSE to proceed if this isn't the intended base M4.

Most published "M4" LLM numbers are mislabeled M4 Pro/Max. This gate stops the whole
project from optimizing against the wrong hardware. Writes results/sysinfo.json.
"""
import json
import os
import re
import subprocess
import sys

EXPECTED = {
    "model_id_prefix": "Mac16",        # base M4 mini is Mac16,10
    "chip_contains": "Apple M4",
    "gpu_cores": 10,                    # base M4 = 10 GPU cores (Pro=16/20, Max=32/40)
    "min_ram_gb": 15,                   # 16 GB nominal
}


def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def sysctl(key):
    return sh(f"sysctl -n {key} 2>/dev/null")


def gpu_core_count():
    out = sh("system_profiler SPDisplaysDataType 2>/dev/null")
    m = re.search(r"Total Number of Cores:\s*(\d+)", out)
    return int(m.group(1)) if m else None


def main():
    info = {
        "platform": sys.platform,
        "model_id": sysctl("hw.model"),
        "chip": sysctl("machdep.cpu.brand_string"),
        "physical_cpu": sysctl("hw.physicalcpu"),
        "p_cores": sysctl("hw.perflevel0.physicalcpu"),
        "e_cores": sysctl("hw.perflevel1.physicalcpu"),
        "ram_bytes": sysctl("hw.memsize"),
        "page_size": sysctl("hw.pagesize"),
        "cacheline": sysctl("hw.cachelinesize"),
        "l2_pcluster": sysctl("hw.perflevel0.l2cachesize"),
        "gpu_cores": gpu_core_count(),
        "macos": sh("sw_vers -productVersion"),
        "macos_build": sh("sw_vers -buildVersion"),
        "metal": None,
    }
    disp = sh("system_profiler SPDisplaysDataType 2>/dev/null")
    mm = re.search(r"Metal Support:\s*(.+)", disp)
    if mm:
        info["metal"] = mm.group(1).strip()
    try:
        info["ram_gb"] = round(int(info["ram_bytes"]) / (1024**3), 1) if info["ram_bytes"] else None
    except Exception:
        info["ram_gb"] = None

    os.makedirs("results", exist_ok=True)
    with open("results/sysinfo.json", "w") as f:
        json.dump(info, f, indent=2)

    print(json.dumps(info, indent=2))

    # --- verification ---
    problems = []
    if info["platform"] != "darwin":
        problems.append(f"Not macOS (platform={info['platform']}). This project targets a base M4 Mac mini.")
    if info["model_id"] and not info["model_id"].startswith(EXPECTED["model_id_prefix"]):
        problems.append(f"Model id {info['model_id']!r} != expected prefix {EXPECTED['model_id_prefix']!r}.")
    if info["chip"] and EXPECTED["chip_contains"] not in info["chip"]:
        problems.append(f"Chip {info['chip']!r} does not contain {EXPECTED['chip_contains']!r} (Pro/Max/other?).")
    if info["gpu_cores"] and info["gpu_cores"] != EXPECTED["gpu_cores"]:
        problems.append(
            f"GPU has {info['gpu_cores']} cores, expected {EXPECTED['gpu_cores']} for a BASE M4. "
            f"A Pro/Max has more bandwidth and DIFFERENT performance — numbers will not be comparable."
        )
    if info.get("ram_gb") and info["ram_gb"] < EXPECTED["min_ram_gb"]:
        problems.append(f"RAM {info['ram_gb']} GB < expected ~16 GB.")

    print("\n" + "=" * 60)
    if problems:
        print("MACHINE MISMATCH — do NOT proceed without recording this:")
        for p in problems:
            print("  ! " + p)
        print("Write the mismatch to state/RESUME_STATE.md and STOP, or adjust EXPECTED if intentional.")
        sys.exit(2)
    print("OK: machine matches the intended base M4 Mac mini. Proceed.")
    sys.exit(0)


if __name__ == "__main__":
    main()
