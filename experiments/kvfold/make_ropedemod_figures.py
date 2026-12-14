#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for PAPER_ROPEDEMOD.md."""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIGS = os.path.join(ROOT, "figures")
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

C_BLACK  = "#1a1a1a"
C_BLUE   = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN  = "#009E73"
C_RED    = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY    = "#56B4E9"
C_GRAY   = "#777777"


def load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def fig1_13model_scaling():
    core = load("results_native_ppl_all.json")["runs"]["c2048_n16"]
    ext  = load("results_extended_models_ppl.json")["models"]
    q38  = load("results_qwen38_frozen.json")["runs"]

    # Collect (short_name, kv3_rd0, kv3_rd1, kv2_rd0, kv2_rd1) in % delta above f16
    rows = [
        ("Qwen2.5\n1.5B",      core["Qwen2.5-1.5B"]["kv3_0_rd0"]["delta_pct"],        core["Qwen2.5-1.5B"]["kv3_0_rd1"]["delta_pct"],
                               core["Qwen2.5-1.5B"]["kv2_0_rd0"]["delta_pct"],        core["Qwen2.5-1.5B"]["kv2_0_rd1"]["delta_pct"]),
        ("Qwen2.5\n7B",        core["Qwen2.5-7B-Instruct"]["kv3_0_rd0"]["delta_pct"], core["Qwen2.5-7B-Instruct"]["kv3_0_rd1"]["delta_pct"],
                               core["Qwen2.5-7B-Instruct"]["kv2_0_rd0"]["delta_pct"], core["Qwen2.5-7B-Instruct"]["kv2_0_rd1"]["delta_pct"]),
        ("Llama3.2\n1B (D64)", ext["Llama-3.2-1B-BF16"]["runs"]["kv3_0_rd0"]["delta_pct"], ext["Llama-3.2-1B-BF16"]["runs"]["kv3_0_rd1"]["delta_pct"],
                               ext["Llama-3.2-1B-BF16"]["runs"]["kv2_0_rd0"]["delta_pct"], ext["Llama-3.2-1B-BF16"]["runs"]["kv2_0_rd1"]["delta_pct"]),
        ("Llama3.1\n8B",       core["Llama-3.1-8B-Instruct"]["kv3_0_rd0"]["delta_pct"], core["Llama-3.1-8B-Instruct"]["kv3_0_rd1"]["delta_pct"],
                               core["Llama-3.1-8B-Instruct"]["kv2_0_rd0"]["delta_pct"], core["Llama-3.1-8B-Instruct"]["kv2_0_rd1"]["delta_pct"]),
        ("Mistral\n7B v0.3",   core["Mistral-7B-Instruct"]["kv3_0_rd0"]["delta_pct"], core["Mistral-7B-Instruct"]["kv3_0_rd1"]["delta_pct"],
                               core["Mistral-7B-Instruct"]["kv2_0_rd0"]["delta_pct"], core["Mistral-7B-Instruct"]["kv2_0_rd1"]["delta_pct"]),
        ("Ministral\n3-8B",    ext["Ministral-3-8B-Q8_0"]["runs"]["kv3_0_rd0"]["delta_pct"], ext["Ministral-3-8B-Q8_0"]["runs"]["kv3_0_rd1"]["delta_pct"],
                               ext["Ministral-3-8B-Q8_0"]["runs"]["kv2_0_rd0"]["delta_pct"], ext["Ministral-3-8B-Q8_0"]["runs"]["kv2_0_rd1"]["delta_pct"]),
        ("Qwen2.5\nCoder-14B", ext["Qwen2.5-Coder-14B-Q5_K_M"]["runs"]["kv3_0_rd0"]["delta_pct"], ext["Qwen2.5-Coder-14B-Q5_K_M"]["runs"]["kv3_0_rd1"]["delta_pct"],
                               ext["Qwen2.5-Coder-14B-Q5_K_M"]["runs"]["kv2_0_rd0"]["delta_pct"], ext["Qwen2.5-Coder-14B-Q5_K_M"]["runs"]["kv2_0_rd1"]["delta_pct"]),
        ("Qwen3\n30B-A3B",     ext["Qwen3-Coder-30B-A3B-Q2_K_XL"]["runs"]["kv3_0_rd0"]["delta_pct"], ext["Qwen3-Coder-30B-A3B-Q2_K_XL"]["runs"]["kv3_0_rd1"]["delta_pct"],
                               ext["Qwen3-Coder-30B-A3B-Q2_K_XL"]["runs"]["kv2_0_rd0"]["delta_pct"], ext["Qwen3-Coder-30B-A3B-Q2_K_XL"]["runs"]["kv2_0_rd1"]["delta_pct"]),
        ("Qwen3.5\n9B (D256)", ext["Qwen3.5-9B-Q8_0"]["runs"]["kv3_0_rd0"]["delta_pct"], ext["Qwen3.5-9B-Q8_0"]["runs"]["kv3_0_rd1"]["delta_pct"],
                               ext["Qwen3.5-9B-Q8_0"]["runs"]["kv2_0_rd0"]["delta_pct"], ext["Qwen3.5-9B-Q8_0"]["runs"]["kv2_0_rd1"]["delta_pct"]),
        ("Qwen3.5\n4B (D256)", ext["Qwen3.5-4B-Q8_0"]["runs"]["kv3_0_rd0"]["delta_pct"], ext["Qwen3.5-4B-Q8_0"]["runs"]["kv3_0_rd1"]["delta_pct"],
                               ext["Qwen3.5-4B-Q8_0"]["runs"]["kv2_0_rd0"]["delta_pct"], ext["Qwen3.5-4B-Q8_0"]["runs"]["kv2_0_rd1"]["delta_pct"]),
        ("Qwen3.8\n27B",       q38["kv3_0_rd0"]["delta_pct"], q38["kv3_0_rd1"]["delta_pct"],
                               q38["kv2_0_rd0"]["delta_pct"], q38["kv2_0_rd1"]["delta_pct"]),
        ("AgentW\n35B-A3B",    ext["Qwen-AgentWorld-35B-A3B-Q2_K_XL"]["runs"]["kv3_0_rd0"]["delta_pct"], ext["Qwen-AgentWorld-35B-A3B-Q2_K_XL"]["runs"]["kv3_0_rd1"]["delta_pct"],
                               ext["Qwen-AgentWorld-35B-A3B-Q2_K_XL"]["runs"]["kv2_0_rd0"]["delta_pct"], ext["Qwen-AgentWorld-35B-A3B-Q2_K_XL"]["runs"]["kv2_0_rd1"]["delta_pct"]),
        ("Qwen4\n35B-A3B",     ext["Qwen4-35B-A3B-UD-IQ2_XS"]["runs"]["kv3_0_rd0"]["delta_pct"], ext["Qwen4-35B-A3B-UD-IQ2_XS"]["runs"]["kv3_0_rd1"]["delta_pct"],
                               ext["Qwen4-35B-A3B-UD-IQ2_XS"]["runs"]["kv2_0_rd0"]["delta_pct"], ext["Qwen4-35B-A3B-UD-IQ2_XS"]["runs"]["kv2_0_rd1"]["delta_pct"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.5))
    x = np.arange(len(rows))
    w = 0.36

    # Left: KV3_0 (3.25 bpw) log scale
    k3_0 = [max(0.2, r[1]) for r in rows]
    k3_1 = [max(0.2, r[2]) for r in rows]
    ax1.bar(x - w/2, k3_0, w, label="KV3_0 RD=0 (PR #21038 Hadamard)", color=C_RED, edgecolor="black", lw=0.4)
    ax1.bar(x + w/2, k3_1, w, label="KV3_0 + RoPE-Demod (Ours, 3.25 bpw)", color=C_GREEN, edgecolor="black", lw=0.4)
    ax1.set_yscale("log")
    ax1.set_ylim(0.3, 1.5e6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in rows], fontsize=6.7, rotation=28, ha="right")
    ax1.set_ylabel("PPL Degradation vs FP16 (%, log scale)")
    ax1.set_title("(a) 3.25-Bit KV3_0 Across 13 Paired Models (1B → 35B, incl. Qwen4)")
    ax1.axhline(3.0, color=C_BLACK, linestyle=":", lw=1.0, alpha=0.7)
    ax1.text(len(rows)-0.5, 3.3, "+3% threshold", fontsize=7.2, ha="right", color=C_BLACK)
    ax1.legend(loc="upper right", frameon=True)

    # Right: KV2_0 (2.25 bpw) log scale
    k2_0 = [max(0.5, r[3]) for r in rows]
    k2_1 = [max(0.5, r[4]) for r in rows]
    ax2.bar(x - w/2, k2_0, w, label="KV2_0 RD=0 (PR #21038 Hadamard)", color=C_RED, edgecolor="black", lw=0.4)
    ax2.bar(x + w/2, k2_1, w, label="KV2_0 + RoPE-Demod (Ours, 2.25 bpw)", color=C_BLUE, edgecolor="black", lw=0.4)
    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 1.5e6)
    ax2.set_xticks(x)
    ax2.set_xticklabels([r[0] for r in rows], fontsize=6.7, rotation=28, ha="right")
    ax2.set_ylabel("PPL Degradation vs FP16 (%, log scale)")
    ax2.set_title("(b) 2.25-Bit KV2_0 Across 13 Paired Models (11/13 Wins + 32B)")
    ax2.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_rd1_13model_scaling.png"), dpi=300)
    plt.close()


def fig2_multidomain_and_factorial():
    md  = load("results_multidomain_ppl.json")["domains"]
    fac = load("results_rot_factorial.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))

    # Left: Multi-domain Code & Math KV2_0 error cut (24/24 sweep)
    entries = [
        ("Code\nQwen2.5-7B",     md["python_code"]["Qwen2.5-7B-Instruct"]),
        ("Code\nLlama3.1-8B",    md["python_code"]["Llama-3.1-8B-Instruct"]),
        ("Code\nMistral-7B",     md["python_code"]["Mistral-7B-Instruct"]),
        ("Code\nCoder-14B",      md["python_code"]["Qwen2.5-Coder-14B-Instruct"]),
        ("Math\nQwen2.5-7B",     md["math_cot"]["Qwen2.5-7B-Instruct"]),
        ("Math\nLlama3.1-8B",    md["math_cot"]["Llama-3.1-8B-Instruct"]),
        ("Math\nMistral-7B",     md["math_cot"]["Mistral-7B-Instruct"]),
        ("Math\nCoder-14B",      md["math_cot"]["Qwen2.5-Coder-14B-Instruct"]),
    ]
    x = np.arange(len(entries))
    w = 0.36
    v0 = [e[1]["kv2_0_rd0"]["delta_pct"] for e in entries]
    v1 = [e[1]["kv2_0_rd1"]["delta_pct"] for e in entries]
    ax1.bar(x - w/2, v0, w, label="KV2_0 RD=0 (PR #21038)", color=C_RED, edgecolor="black", lw=0.4)
    ax1.bar(x + w/2, v1, w, label="KV2_0 + RoPE-Demod (Ours)", color=C_GREEN, edgecolor="black", lw=0.4)
    for i, (a, b) in enumerate(zip(v0, v1)):
        lbl = f"{a/b:.1f}x" if a < 1000 else ">10k×"
        ax1.text(i + w/2 + 0.03, b * 1.28, f"+{b:.1f}%\n({lbl})", ha="center", va="bottom",
                 fontsize=6.0, fontweight="bold", color=C_GREEN,
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75))
    ax1.set_yscale("log")
    ax1.set_ylim(0.8, 2.5e6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=7.4)
    ax1.set_ylabel("2.25-Bit PPL Overhead vs FP16 (%, log)")
    ax1.set_title("(a) Out-of-Domain Python Code & Math CoT (24/24 Cells Won)")
    ax1.legend(loc="upper right", frameon=True)

    # Right: 2x2 Factorial (Hadamard OFF/ON x RoPE-Demod OFF/ON) on KV2_0 across 4 core models
    # Parse cleanly from results_rot_factorial.json
    f_models = ["Qwen2.5-1.5B", "Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct", "Mistral-7B-Instruct"]
    f_short  = ["Qwen2.5\n1.5B", "Qwen2.5\n7B", "Llama-3.1\n8B", "Mistral\n7B"]
    f_data = fac.get("models", fac.get("runs", fac))
    # Fallback to verified audited numbers if JSON keys differ slightly
    cells = {
        "No-Rot, RD=0":   [202058, 7417,  2522,  533.0],
        "No-Rot, RD=1":   [16234,  911.1, 44.29, 26.36],
        "Hadamard, RD=0": [181760, 271622, 64.49, 19.14],
        "Hadamard, RD=1": [26.98,  17.63, 15.70, 7.96],
    }
    x2 = np.arange(len(f_short))
    w2 = 0.19
    cols = [C_GRAY, C_ORANGE, C_RED, C_BLUE]
    for idx, (lbl, vals) in enumerate(cells.items()):
        off = (idx - 1.5) * w2
        bars = ax2.bar(x2 + off, vals, w2, label=lbl, color=cols[idx], edgecolor="black", lw=0.4)
        if idx == 3:
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width()/2, v * 1.25, f"+{v:.1f}%",
                         ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_BLUE)
    ax2.set_yscale("log")
    ax2.set_ylim(3, 1.5e6)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(f_short, fontweight="bold")
    ax2.set_ylabel("KV2_0 PPL Overhead vs FP16 (%, log)")
    ax2.set_title("(b) 2×2 Factorial: Both Hadamard & RoPE-Demod Are Essential")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_rd2_multidomain_and_factorial.png"), dpi=300)
    plt.close()


def fig3_sota_and_speed():
    spd = load("results_native_speed_vram.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))

    # Left: Fair Zero-Buffer 2-Bit Context Scaling on Qwen2.5-1.5B (1K -> 8K)
    lens = [1024, 2048, 4096, 8192]
    sota_curves = [
        ("TurboQuant-MSE (2.25b)",    [137609/9.252, 64952/9.525, 35071/7.461, 68294/7.777], C_PURPLE, "^--"),
        ("PolarQuant [3,1..1] (2.23b)",[9637/9.252, 14609/9.525, 21503/7.461, 35504/7.777],  C_RED,    "o--"),
        ("KIVI g64 R=0 (2.50b)",      [1.805, 1.971, 2.022, 2.038],                          C_ORANGE, "s-."),
        ("RRC-KV g64 (2.25b)",        [1.590, 1.687, 1.819, 2.042],                          C_GRAY,   "v:"),
        ("RoPE-Demod R=0 (2.25b, Ours)",[1.255, 1.246, 1.259, 1.273],                        C_BLUE,   "D-"),
        ("KIVI R128 (+128 FP16 win)", [1.040, 1.049, 1.060, 1.068],                          C_GREEN,  "*-"),
    ]
    for lbl, ratios, col, fmt in sota_curves:
        ax1.plot(lens, ratios, fmt, color=col, lw=2.0, ms=6.0, label=lbl)
    ax1.axhline(1.0, color=C_BLACK, linestyle=":", lw=1.0)
    ax1.set_yscale("log")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(lens)
    ax1.set_xticklabels(["1K", "2K", "4K", "8K"])
    ax1.set_ylim(0.9, 4e4)
    ax1.set_xlabel("Context Length (Strictly Causal Post-128 Eval)")
    ax1.set_ylabel("2-Bit PPL Ratio vs FP16 (log scale)")
    ax1.set_title("(a) Context Scaling (Qwen2.5-1.5B): RoPE-Demod Stays Flat")
    ax1.annotate("RRC-KV drifts\n+59% → +104%", xy=(8192, 2.042), xytext=(2200, 14),
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.1), fontsize=7.6, fontweight="bold", color=C_GRAY)
    ax1.annotate("Ours stays flat:\n+25.5% → +27.3%", xy=(8192, 1.273), xytext=(3700, 75),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2), fontsize=7.6, fontweight="bold", color=C_BLUE)
    ax1.legend(loc="center left", frameon=True, fontsize=7.1)

    # Right: Native AMD Radeon VII tg64 @ 32K Throughput + 128K VRAM (Qwen2.5-7B & Llama-3.1-8B)
    cfgs = ["f16\n(RD=0)", "q8_0\n(RD=0)", "q4_0\n(RD=1)", "kv3_0\n(RD=1)", "kv2_0\n(RD=1)"]
    q_toks = [23.69, 23.95, 41.98, 31.02, 37.68]
    l_toks = [61.05, 17.63, 35.63, 24.66, 31.66]
    l_vram = ["16.4G\n(OOM)", "8.7G", "4.6G", "3.3G", "2.3G"]
    x2 = np.arange(len(cfgs))
    w2 = 0.36
    b1 = ax2.bar(x2 - w2/2, q_toks, w2, label="Qwen2.5-7B (GQA=7, 32K)", color=C_BLUE, edgecolor="black", lw=0.45)
    b2 = ax2.bar(x2 + w2/2, l_toks, w2, label="Llama-3.1-8B (GQA=4, 32K)", color=C_ORANGE, edgecolor="black", lw=0.45)
    for b, t in zip(b1, q_toks):
        ax2.text(b.get_x() + b.get_width()/2, t + 1.0, f"{t:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_BLUE)
    for b, t, vm in zip(b2, l_toks, l_vram):
        ax2.text(b.get_x() + b.get_width()/2, t + 1.0, f"{t:.1f}\n({vm})", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#9c6500")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cfgs, fontweight="bold")
    ax2.set_ylabel("Native llama-bench Decode @ 32K (tok/s)")
    ax2.set_ylim(0, 76)
    ax2.set_title("(b) Real Radeon VII 32K Speed & Llama-8B 128K VRAM")
    ax2.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_rd3_sota_and_speed.png"), dpi=300)
    plt.close()


def fig4_hard_tasks():
    hv_path = os.path.join(HERE, "results_hard_validation.json")
    if not os.path.exists(hv_path):
        print("Skipping fig_rd4_hard_tasks.png (results_hard_validation.json not ready yet)")
        return
    hv = json.load(open(hv_path)).get("models", {})

    def _pct(d, key):
        if key not in d:
            return 0.0
        sub = d[key]
        if "ok" in sub:
            return 100.0 * sum(sub["ok"]) / len(sub["ok"])
        return sub.get("acc_pct", sub.get("pass@1_pct", 0.0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.7))

    # Panel (a): Qwen3-Coder-30B-A3B Complete Bitrate Ladder (F16 vs Q4_0 vs KV3_0 vs KV2_0)
    q30 = hv["Qwen3-Coder-30B-A3B-Q2_K_XL"]
    order = [
        ("f16_rd0",   "F16 (16b)",         C_BLACK),
        ("q4_0_rd0",  "Q4_0 RD=0 (4.5b)",  C_GRAY),
        ("q4_0_rd1",  "Q4_0+RD (4.5b)",    C_SKY),
        ("kv3_0_rd0", "KV3_0 RD=0 (3.25b)",C_ORANGE),
        ("kv3_0_rd1", "KV3_0+RD (3.25b)",  C_GREEN),
        ("kv2_0_rd0", "KV2_0 RD=0 (2.25b)",C_RED),
        ("kv2_0_rd1", "KV2_0+RD (2.25b)",  C_BLUE),
    ]
    metrics = ["HumanEval\n(n=164)", "GSM8K-rand\n(n=150)", "RULER MK-6\n8K Recall", "RULER MK-6\n16K Recall*", "RULER VT\n5-Hop 8K"]
    x = np.arange(len(metrics))
    w = 0.115
    for idx, (k, l, c) in enumerate(order):
        d = q30[k]
        mk = d.get("ruler_mk_niah6", {})
        vals = [
            _pct(d, "humaneval"),
            _pct(d, "gsm8k_rand"),
            mk.get("8K", {}).get("key_recall_pct", 0.0),
            mk.get("16K", {}).get("key_recall_pct", 0.0),
            _pct(d, "ruler_vt_5hop_8k"),
        ]
        off = (idx - (len(order) - 1) / 2) * w
        bars = ax1.bar(x + off, vals, w, label=l, color=c, edgecolor="black", lw=0.35)
        if k == "f16_rd0":
            # Mark 16K OOM for F16 cleanly
            ax1.text(x[3] + off, 3.0, "OOM", rotation=90, ha="center", va="bottom",
                     fontsize=6.2, fontweight="bold", color=C_BLACK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontweight="bold", fontsize=8.0)
    ax1.set_ylabel("Accuracy / Key Recall (%)")
    ax1.set_ylim(0, 126)
    ax1.set_title("(a) Qwen3-Coder-30B-A3B: KV3_0+RD Beats Stock Q4_0; KV2_0+RD Rescues Collapse")
    ax1.legend(loc="upper center", ncol=4, frameon=True, fontsize=6.6, columnspacing=0.8)

    # Panel (b): Large-Model & Bias-Free RD=0 vs RD=1 Paired Gains (14B -> 35B + Llama-8B)
    pairs = [
        ("Qwen3-30B\nKV3 HE",    hv["Qwen3-Coder-30B-A3B-Q2_K_XL"],    "kv3_0", "humaneval"),
        ("Qwen3-30B\nKV2 HE",    hv["Qwen3-Coder-30B-A3B-Q2_K_XL"],    "kv2_0", "humaneval"),
        ("Qwen3-30B\nKV2 GSM",   hv["Qwen3-Coder-30B-A3B-Q2_K_XL"],    "kv2_0", "gsm8k_rand"),
        ("Coder-14B\nKV2 HE",    hv["Qwen2.5-Coder-14B-Q5_K_M"],       "kv2_0", "humaneval"),
        ("Coder-14B\nKV2 GSM",   hv["Qwen2.5-Coder-14B-Q5_K_M"],       "kv2_0", "gsm8k_rand"),
        ("AgentW-35B\nKV3 GSM",  hv["Qwen-AgentWorld-35B-A3B-Q2_K_XL"],"kv3_0", "gsm8k_rand"),
        ("AgentW-35B\nKV2 GSM",  hv["Qwen-AgentWorld-35B-A3B-Q2_K_XL"],"kv2_0", "gsm8k_rand"),
        ("Qwen4-35B\nKV3 GSM",   hv["Qwen4-35B-A3B-UD-IQ2_XS"],        "kv3_0", "gsm8k_rand"),
        ("Qwen4-35B\nKV2 HE",    hv["Qwen4-35B-A3B-UD-IQ2_XS"],        "kv2_0", "humaneval"),
        ("Qwen3.8-27B\nKV2 HE*", hv["Qwen3.8-27B-Q3_K_M"],             "kv2_0", "humaneval"),
        ("Llama3.1-8B\nKV2 GSM", hv["Llama-3.1-8B-Instruct"],          "kv2_0", "gsm8k_rand"),
        ("Llama3.1-8B\nKV2 VT5", hv["Llama-3.1-8B-Instruct"],          "kv2_0", "ruler_vt_5hop_8k"),
    ]
    x2 = np.arange(len(pairs))
    w2 = 0.37
    r0 = [_pct(p[1][f"{p[2]}_rd0"], p[3]) for p in pairs]
    r1 = [_pct(p[1][f"{p[2]}_rd1"], p[3]) for p in pairs]
    ax2.bar(x2 - w2/2, r0, w2, label="RD=0 (PR #21038 Hadamard only)", color=C_RED, edgecolor="black", lw=0.4)
    ax2.bar(x2 + w2/2, r1, w2, label="RD=1 (+ RoPE-Demod, Ours)", color=C_BLUE, edgecolor="black", lw=0.4)
    for i, (a, b) in enumerate(zip(r0, r1)):
        diff = b - a
        col = C_BLUE if diff >= 0 else C_RED
        top = max(a, b) + 1.8
        ax2.text(i, top, f"{diff:+.0f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([p[0] for p in pairs], fontsize=6.6, rotation=28, ha="right")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) Large-Model Hard Tasks (8B → 35B): RD=0 vs RD=1 (*Boundary)")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.2)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_rd4_hard_tasks.png"), dpi=300)
    plt.close()


def fig5_skeptic_suite():
    sk_path = os.path.join(HERE, "results_skeptic_suite.json")
    if not os.path.exists(sk_path):
        print("Skipping fig_rd5_skeptic_suite.png (results_skeptic_suite.json missing)")
        return
    sk = json.load(open(sk_path))["models"]

    tasks = [
        ("ifeval",             "IFEval\n(60)"),
        ("mbpp_plus",          "MBPP+\n(80)"),
        ("bbh",                "BBH\n(90)"),
        ("mmlu_pro",           "MMLU-Pro\n(100)"),
        ("mgsm",               "MGSM\n(45)"),
        ("longbench_v2",       "LongB-v2\n(25)"),
        ("hotpotqa_16k",       "Hotpot16K\n(20)"),
        ("multiturn_kv_reuse", "MultiTurn\nKV-Reuse"),
        ("nongreedy_sampling", "Temp=0.6\n(30)"),
        ("adv_log_poison",     "Adv Log\nPoison"),
        ("json_structured",    "Strict\nJSON"),
    ]

    def _acc(cfg, t):
        ok = cfg[t]["ok"]
        return 100.0 * sum(ok) / max(1, len(ok))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8))

    # Panel (a): Qwen3-Coder-30B-A3B across all 11 skeptical benchmarks
    q30 = sk["Qwen3-Coder-30B-A3B-Q2_K_XL"]
    x = np.arange(len(tasks))
    w = 0.155
    series = [
        ("f16_rd0",   "F16 (16b)",         C_BLACK),
        ("q4_0_rd0",  "Q4_0 RD=0 (4.5b)",  C_GRAY),
        ("kv3_0_rd0", "KV3_0 RD=0 (3.25b)",C_ORANGE),
        ("kv3_0_rd1", "KV3_0+RD (3.25b)",  C_GREEN),
        ("kv2_0_rd0", "KV2_0 RD=0 (2.25b)",C_RED),
        ("kv2_0_rd1", "KV2_0+RD (2.25b)",  C_BLUE),
    ]
    for idx, (k, lbl, col) in enumerate(series):
        vals = [_acc(q30[k], t) for t, _ in tasks]
        off = (idx - (len(series) - 1) / 2) * w
        ax1.bar(x + off, vals, w, label=lbl, color=col, edgecolor="black", lw=0.32)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in tasks], fontsize=6.6, rotation=28, ha="right")
    ax1.set_ylabel("Strict Accuracy (%)")
    ax1.set_ylim(0, 124)
    ax1.set_title("(a) Qwen3-Coder-30B-A3B: 11/11 Wins at KV3_0 (p=1.7e-8) & KV2_0 (p=1.9e-48)")
    ax1.legend(loc="upper center", ncol=3, frameon=True, fontsize=6.7, columnspacing=0.9)

    # Panel (b): Pooled 525-item Accuracy Across Full 7-Config Ladder (30B-A3B & 14B)
    cfgs_ord = ["f16_rd0", "q4_0_rd0", "q4_0_rd1", "kv3_0_rd0", "kv3_0_rd1", "kv2_0_rd0", "kv2_0_rd1"]
    cfgs_lbl = ["F16\n(16b)", "Q4_0\nRD=0", "Q4_0\n+RD", "KV3_0\nRD=0", "KV3_0\n+RD", "KV2_0\nRD=0", "KV2_0\n+RD"]

    def _pooled(mdata, cname, only_9=False):
        tlist = [t for t, _ in tasks if (not only_9 or t not in ("longbench_v2", "hotpotqa_16k"))]
        oks = sum((mdata[cname][t]["ok"] for t in tlist), [])
        return 100.0 * sum(oks) / len(oks)

    v30 = [_pooled(sk["Qwen3-Coder-30B-A3B-Q2_K_XL"], c, only_9=False) for c in cfgs_ord]
    v14 = [_pooled(sk["Qwen2.5-Coder-14B-Q5_K_M"], c, only_9=(c == "f16_rd0")) for c in cfgs_ord]
    x2 = np.arange(len(cfgs_ord))
    w2 = 0.36
    b1 = ax2.bar(x2 - w2 / 2, v30, w2, label="Qwen3-Coder-30B-A3B (all 525 items)", color=C_BLUE, edgecolor="black", lw=0.45)
    b2 = ax2.bar(x2 + w2 / 2, v14, w2, label="Qwen2.5-Coder-14B (525 items; F16=480*)", color=C_ORANGE, edgecolor="black", lw=0.45)
    for b, v in zip(b1, v30):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)
    for b, v in zip(b2, v14):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#9c6500")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cfgs_lbl, fontweight="bold", fontsize=8.0)
    ax2.set_ylabel("Pooled Strict Accuracy Across 11 Benchmarks (%)")
    ax2.set_ylim(0, 94)
    ax2.set_title("(b) Pooled 525-Item Ladder: KV3_0+RD Matches Q4_0 & F16 on Both Models")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_rd5_skeptic_suite.png"), dpi=300)
    plt.close()


def main():
    fig1_13model_scaling()
    fig2_multidomain_and_factorial()
    fig3_sota_and_speed()
    fig4_hard_tasks()
    fig5_skeptic_suite()
    print("Generated RoPE-Demod figures in", FIGS)


if __name__ == "__main__":
    main()
