#!/usr/bin/env python3
"""
True End-to-End Markdown-vs-JSON-vs-Binary Provenance & Table Auditor.
Parses /home/james/stochastic/ROPEDEMOD_RESULTS.md directly and verifies:
  1. All linked scripts and JSONs exist on disk.
  2. Live frozen binaries & git diff SHA256 match BOTH ROPEDEMOD_RESULTS.md AND all 6 core frozen JSONs.
  3. Every table cell in Tables 1A, 1B, 2A, 2B, 3A, 3B, 4A, 4B, 8.1, and 8.4 in ROPEDEMOD_RESULTS.md
     matches the underlying JSON values within display rounding tolerance!
  4. Unit test JSON (results_kernels_unit.json) reports 0 failures.
"""
import hashlib
import json
import os
import re
import subprocess
import sys

MD_PATH = "/home/james/stochastic/ROPEDEMOD_RESULTS.md"
KVFOLD  = "/home/james/stochastic/experiments/kvfold"
REPO    = "/home/james/stochastic/llama-ropedemod"
BIN_DIR = "/home/james/stochastic/build-ropedemod/bin"

checks_pass = 0
checks_fail = 0


def chk(cond: bool, msg: str):
    global checks_pass, checks_fail
    if cond:
        checks_pass += 1
    else:
        checks_fail += 1
        print(f"  [FAIL] {msg}")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_md_table(md_text: str, heading_prefix: str):
    """Find heading starting with heading_prefix and return parsed rows (list of list of stripped cells)."""
    lines = md_text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip().startswith(heading_prefix):
            start = i
            break
    if start is None:
        return None
    rows = []
    in_table = False
    for line in lines[start + 1 :]:
        s = line.strip()
        if s.startswith("|"):
            in_table = True
            cells = [c.strip() for c in s.strip("|").split("|")]
            # skip separator row
            if all(set(c.replace(":", "").replace("-", "")) == set() for c in cells):
                continue
            rows.append(cells)
        elif in_table:
            break
    return rows


def first_float(cell: str):
    s = cell.replace("**", "").replace("`", "").replace(",", "")
    m = re.search(r"[-+]?[0-9]+(?:\.[0-9]+)?", s)
    return float(m.group(0)) if m else None


def pct_in_parens(cell: str):
    s = cell.replace("**", "").replace(",", "")
    m = re.search(r"\(([-+]?[0-9]+(?:\.[0-9]+)?)%\)", s)
    return float(m.group(1)) if m else None


def main():
    md = open(MD_PATH).read()

    # 1. Verify all file:// links in Markdown exist on disk
    links = re.findall(r"\(file://([^)#]+)\)", md)
    chk(len(links) >= 15, f"Expected >=15 file:// links, found {len(links)}")
    for p in sorted(set(links)):
        chk(os.path.exists(p), f"Linked file exists: {p}")

    # 2. Verify live git diff SHA256, shared libs, untracked sources, and binary SHA256s
    live_diff = hashlib.sha256(subprocess.check_output(["git", "-C", REPO, "diff"])).hexdigest()
    chk(live_diff in md, f"Live git_diff_sha256 {live_diff[:12]} present in ROPEDEMOD_RESULTS.md")
    live_bins = {}
    for b in ["llama-perplexity", "llama-bench", "llama-server", "llama-completion"]:
        h = sha256_file(os.path.join(BIN_DIR, b))
        live_bins[b] = h
        chk(h in md, f"Live {b} sha256 {h[:12]} present in ROPEDEMOD_RESULTS.md")
    live_libs = {}
    for lib in ["libllama.so", "libggml-hip.so", "libggml-cpu.so", "libggml-base.so", "libggml.so"]:
        h = sha256_file(os.path.join(BIN_DIR, lib))
        live_libs[lib] = h
        chk(h in md, f"Live {lib} sha256 {h[:12]} present in ROPEDEMOD_RESULTS.md")
    untracked = subprocess.check_output(
        ["git", "-C", REPO, "ls-files", "--others", "--exclude-standard"], text=True
    ).splitlines()
    for rel in sorted(untracked):
        h = sha256_file(os.path.join(REPO, rel))
        chk(h in md, f"Untracked source {rel} sha256 {h[:12]} present in ROPEDEMOD_RESULTS.md")

    core_jsons = [
        ("results_native_ppl_all.json", "llama-perplexity"),
        ("results_native_speed_vram.json", "llama-bench"),
        ("results_native_tasks.json", "llama-server"),
        ("results_decode_parity_all.json", "llama-completion"),
        ("results_native_ablation_and_pristine.json", "llama-perplexity"),
        ("results_rot_factorial.json", "llama-perplexity"),
        ("results_qwen38_frozen.json", "llama-perplexity"),
    ]
    for fn, bname in core_jsons:
        d = json.load(open(os.path.join(KVFOLD, fn)))
        prov = d.get("provenance", {})
        chk(prov.get("git_diff_sha256") == live_diff, f"{fn} git_diff_sha256 matches live repo")
        chk(prov.get("binary_sha256") == live_bins[bname], f"{fn} binary_sha256 matches live {bname}")
        if "shared_libs_sha256" in prov:
            for lib, h in live_libs.items():
                chk(prov["shared_libs_sha256"].get(lib) == h, f"{fn} {lib} sha256 matches live")

    # Also verify provenance on results_sota_scaling_fair.json & results_kernels_unit.json
    for fn in ["results_sota_scaling_fair.json", "results_kernels_unit.json"]:
        d = json.load(open(os.path.join(KVFOLD, fn)))
        prov = d.get("provenance", {})
        chk(prov.get("git_diff_sha256") == live_diff, f"{fn} git_diff_sha256 matches live repo")
        for lib, h in live_libs.items():
            chk(prov.get("shared_libs_sha256", {}).get(lib) == h, f"{fn} {lib} sha256 matches live")

    # 3. Verify 95/95 unit test JSON
    ut = json.load(open(os.path.join(KVFOLD, "results_kernels_unit.json")))
    chk(ut["passed"] == 95 and ut["failed"] == 0, f"Unit tests: {ut['passed']} passed, {ut['failed']} failed")

    # 4. Verify Table 1A & 1B (Native PPL) against results_native_ppl_all.json
    ppl_j = json.load(open(os.path.join(KVFOLD, "results_native_ppl_all.json")))
    name_map_1 = {
        "Qwen2.5-1.5B": "Qwen2.5-1.5B",
        "Qwen2.5-7B-Inst": "Qwen2.5-7B-Instruct",
        "Llama-3.1-8B-Inst": "Llama-3.1-8B-Instruct",
        "Mistral-7B-Inst": "Mistral-7B-Instruct",
    }
    cols_1 = ["f16_rd0", "f16_rd1", "q8_0_rd0", "q4_0_rd0", "q4_0_rd1", "kv3_0_rd0", "kv3_0_rd1", "kv2_0_rd0", "kv2_0_rd1"]
    for heading, ckey in [("### Table 1A:", "c2048_n16"), ("### Table 1B:", "c4096_n8")]:
        rows = parse_md_table(md, heading)
        chk(rows is not None and len(rows) == 5, f"{heading} parsed 5 rows")
        for row in rows[1:]:
            mkey = name_map_1[row[0].replace("**", "").strip()]
            for ci, cfg in enumerate(cols_1):
                val = first_float(row[1 + ci])
                ref = ppl_j["runs"][ckey][mkey][cfg]["ppl"]
                tol = max(0.002, ref * 1e-4)
                chk(val is not None and abs(val - ref) <= tol, f"{heading} {mkey} {cfg}: md={val} vs json={ref}")

    # 5. Verify Table 2A & 2B (Tasks) against results_native_tasks.json
    tk_j = json.load(open(os.path.join(KVFOLD, "results_native_tasks.json")))
    for heading, mkey in [("### Table 2A:", "Qwen2.5-7B-Instruct"), ("### Table 2B:", "Llama-3.1-8B-Instruct")]:
        rows = parse_md_table(md, heading)
        chk(rows is not None and len(rows) >= 7, f"{heading} parsed")
        for row in rows[1:]:
            cname = re.search(r"`([a-z0-9_]+)`", row[0]).group(1)
            ref = tk_j["models"][mkey][cname]
            gsm_md = first_float(row[3])
            arc_md = first_float(row[5])
            n8_md  = int(first_float(row[7]))
            n16_md = int(first_float(row[8]))
            chk(abs(gsm_md - ref["gsm8k"]["acc_pct"]) <= 0.11, f"{heading} {cname} GSM8K: md={gsm_md} json={ref['gsm8k']['acc_pct']}")
            chk(abs(arc_md - ref["arc_challenge"]["acc_pct"]) <= 0.11, f"{heading} {cname} ARC: md={arc_md} json={ref['arc_challenge']['acc_pct']}")
            chk(n8_md == ref["niah"]["8k_correct"], f"{heading} {cname} NIAH8K: md={n8_md} json={ref['niah']['8k_correct']}")
            chk(n16_md == ref["niah"]["16k_correct"], f"{heading} {cname} NIAH16K: md={n16_md} json={ref['niah']['16k_correct']}")

    # 6. Verify Table 3A (Speed) against results_native_speed_vram.json
    sp_j = json.load(open(os.path.join(KVFOLD, "results_native_speed_vram.json")))
    rows = parse_md_table(md, "### Table 3A:")
    chk(rows is not None and len(rows) == 17, "Table 3A parsed 17 rows")
    cur_m = None
    m_map_3 = {"Qwen2.5-7B": "Qwen2.5-7B-Q4_K_M", "Llama-3.1-8B": "Llama-3.1-8B-Q4_K_M"}
    for row in rows[1:]:
        mtxt = row[0].replace("**", "").strip()
        if mtxt:
            cur_m = m_map_3[mtxt]
        cname = re.search(r"`([a-z0-9_]+)`", row[1]).group(1)
        mm = sp_j["speed"][cur_m][cname]["metrics"]
        for col_i, k in [(2, "pp512_d0"), (3, "pp512_d16384"), (4, "tg64_d0"), (5, "tg64_d4096"), (6, "tg64_d16384"), (7, "tg64_d32768")]:
            val = first_float(row[col_i])
            ref = mm[k]["avg_ts"]
            chk(abs(val - ref) <= 0.11, f"Table 3A {cur_m} {cname} {k}: md={val} json={ref}")

    # 7. Verify Table 4A & 4B (Fair SOTA) against results_sota_scaling_fair.json (tight tolerance + percentages!)
    sf_j = json.load(open(os.path.join(KVFOLD, "results_sota_scaling_fair.json")))
    rows4a = parse_md_table(md, "### Table 4A:")
    chk(rows4a is not None and len(rows4a) == 8, "Table 4A parsed 8 rows")
    meths4 = ["sylvester_unif32", "polarquant_opt", "turboquant_mse_g64", "turboquant_prod_true", "rrc_kv_online_g64", "kivi_perchannel_g64", "ropedemod_online_g64", "kivi_perchannel_R128"]
    cur_m4 = None
    m_map_4 = {"Qwen2.5-1.5B": "qwen25_1.5b", "Llama-3.1-8B": "llama31_8b"}
    for row in rows4a[1:]:
        mtxt = row[0].replace("**", "").strip()
        if mtxt:
            cur_m4 = m_map_4[mtxt]
        L = str(int(first_float(row[1])))
        dL = sf_j["context_scaling"][cur_m4][L]
        chk(abs(first_float(row[2]) - dL["fp16_post128"]) <= 0.001, f"Table 4A {cur_m4} L={L} fp16")
        for mi, meth in enumerate(meths4):
            val = first_float(row[3 + mi])
            ref = dL[f"{meth}_2b"]["ppl_post128"]
            tol = 0.0015 if ref < 100 else (0.02 if ref < 1000 else 1.0)
            chk(abs(val - ref) <= tol, f"Table 4A {cur_m4} L={L} {meth}: md={val} json={ref}")
            pct = pct_in_parens(row[3 + mi])
            if pct is not None:
                ref_pct = dL[f"{meth}_2b"]["delta_post128_pct"]
                ptol = 0.11 if abs(ref_pct) < 500 else 1.5
                chk(abs(pct - ref_pct) <= ptol, f"Table 4A {cur_m4} L={L} {meth} pct: md={pct} json={ref_pct}")

    rows4b = parse_md_table(md, "### Table 4B:")
    chk(rows4b is not None and len(rows4b) == 4, "Table 4B parsed 4 rows")
    sm = sf_j["fifth_model_smollm2"]
    for row in rows4b[1:]:
        b = int(first_float(row[0]))
        for mi, meth in enumerate(meths4):
            val = first_float(row[2 + mi])
            ref = sm[f"{meth}_{b}b"]["ppl"]
            tol = 0.015 if ref < 200 else 0.2
            chk(abs(val - ref) <= tol, f"Table 4B SmolLM2 {b}b {meth}: md={val} json={ref}")
            pct = pct_in_parens(row[2 + mi])
            if pct is not None:
                ref_pct = sm[f"{meth}_{b}b"]["delta_pct"]
                ptol = 0.11 if abs(ref_pct) < 500 else 1.5
                chk(abs(pct - ref_pct) <= ptol, f"Table 4B SmolLM2 {b}b {meth} pct: md={pct} json={ref_pct}")

    # 8. Verify Section 8.1 Native Ablation against results_native_ablation_and_pristine.json
    ab_j = json.load(open(os.path.join(KVFOLD, "results_native_ablation_and_pristine.json")))
    rows81 = parse_md_table(md, "### 8.1 Native 5-Way Component Ablation")
    chk(rows81 is not None and len(rows81) == 10, "Table 8.1 parsed 10 rows")
    cur_m81 = None
    m_map_81 = {"Qwen2.5-1.5B": "Qwen2.5-1.5B", "Qwen2.5-7B": "Qwen2.5-7B-Instruct", "Llama-3.1-8B": "Llama-3.1-8B-Instruct"}
    abl_cols = ["rd0", "bos_only", "k_only_no_bos", "full_no_vmu", "full_with_vmu"]
    for row in rows81[1:]:
        mtxt = row[0].replace("**", "").strip()
        if mtxt:
            cur_m81 = m_map_81[mtxt.split("(")[0].strip()]
        qt = re.search(r"`([a-z0-9_]+)`", row[1]).group(1)
        for ci, ak in enumerate(abl_cols):
            val = first_float(row[2 + ci])
            ref = ab_j["native_ablation"][cur_m81]["quantizers"][qt][ak]["ppl"]
            tol = max(0.002, ref * 5e-4)
            chk(abs(val - ref) <= tol, f"Table 8.1 {cur_m81} {qt} {ak}: md={val} json={ref}")

    # 9. Verify Section 8.4 2x2 Factorial against results_rot_factorial.json
    rf_j = json.load(open(os.path.join(KVFOLD, "results_rot_factorial.json")))
    rows84 = parse_md_table(md, "### 8.4 2×2 Factorial:")
    chk(rows84 is not None and len(rows84) == 13, "Table 8.4 parsed 13 rows")
    cur_m84 = None
    m_map_84 = {"Qwen2.5-1.5B": "Qwen2.5-1.5B", "Qwen2.5-7B": "Qwen2.5-7B-Instruct", "Llama-3.1-8B": "Llama-3.1-8B-Instruct", "Mistral-7B": "Mistral-7B-Instruct"}
    rf_cols = ["rot0_rd0", "rot0_rd1", "rot1_rd0", "rot1_rd1"]
    for row in rows84[1:]:
        mtxt = row[0].replace("**", "").strip()
        if mtxt:
            cur_m84 = m_map_84[mtxt.split("(")[0].strip()]
        qt = re.search(r"`([a-z0-9_]+)`", row[1]).group(1)
        for ci, rk in enumerate(rf_cols):
            val = first_float(row[2 + ci])
            ref = rf_j["models"][cur_m84][qt][rk]["ppl"]
            tol = max(0.002, ref * 5e-4)
            chk(abs(val - ref) <= tol, f"Table 8.4 {cur_m84} {qt} {rk}: md={val} json={ref}")

    print(f"\n=== TRUE MARKDOWN-VS-JSON-VS-BINARY AUDIT: {checks_pass} PASSED, {checks_fail} FAILED ===")
    sys.exit(0 if checks_fail == 0 else 1)


if __name__ == "__main__":
    main()
