"""Automated Receipt & README Integrity Checker (`scripts/verify_receipts.py`).

Uses Python's standard library only. Verifies that every core published metric in
`README.md` resolves directly to a JSON receipt in `reports/`, with internal arithmetic
consistency (duration == tokens / throughput, harmonic mean of telemetry windows, exact
paired probe alignment between Stock and HorizonKV receipts, provenance checks, stale-claim
guards, and markdown link validation).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from statistics import harmonic_mean


def _load(reports_dir: Path, name: str) -> dict:
    p = reports_dir / name
    if not p.exists():
        raise FileNotFoundError(f"Missing required receipt: {p}")
    return json.loads(p.read_text())


def verify_all(repo_root: Path) -> list[str]:
    reports = repo_root / "reports"
    readme = (repo_root / "README.md").read_text()
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # 1. Qwen4-35B 1M Stock vs HorizonKV paired alignment, provenance, arithmetic & README checks
    stock_1m = _load(reports, "phase8_qwen4_35b_stock_1m_receipt.json")
    hkv_1m = _load(reports, "phase8_qwen4_35b_1m_receipt.json")
    check(stock_1m["tokens"] == hkv_1m["tokens"] == 1048576, "1M token count mismatch between stock and HKV receipts")
    check(len(stock_1m["probes"]) == len(hkv_1m["probes"]) == 8, "1M probe count != 8")
    for sp, hp in zip(stock_1m["probes"], hkv_1m["probes"]):
        for k in ("pos", "depth", "key", "expected"):
            check(sp[k] == hp[k], f"1M probe mismatch on {k}: stock={sp[k]} vs hkv={hp[k]}")

    check(bool(hkv_1m.get("provenance")), "1M HKV receipt missing provenance block")
    if "prefill_elapsed_s" in hkv_1m:
        calc_tps = round(float(hkv_1m["tokens"]) / float(hkv_1m["prefill_elapsed_s"]), 1)
        check(
            abs(calc_tps - float(hkv_1m["prefill_tok_s"])) <= 0.5,
            f"1M prefill_tok_s ({hkv_1m['prefill_tok_s']}) disagrees with tokens/elapsed ({calc_tps})",
        )
    tel = hkv_1m.get("telemetry", [])
    if tel:
        hm = round(harmonic_mean(x["prefill_tok_s"] for x in tel), 1)
        check(
            abs(hm - float(hkv_1m["prefill_tok_s"])) <= 2.5,
            f"1M prefill_tok_s ({hkv_1m['prefill_tok_s']}) disagrees with telemetry harmonic mean ({hm})",
        )
        check(tel[-1]["tokens"] == 1048576, "1M telemetry does not end at 1,048,576")

    # Active GPU KV consistency (hot + decode working set == full_attn_gpu_kv_mib)
    hot_kv = float(hkv_1m["hot_attn_gpu_kv_mib"])
    ws_kv = float(hkv_1m["working_set_gpu_kv_mib"])
    active_kv = float(hkv_1m["full_attn_gpu_kv_mib"])
    check(abs((hot_kv + ws_kv) - active_kv) <= 0.1, f"1M active KV mismatch: {hot_kv} + {ws_kv} != {active_kv}")
    check(f"{active_kv:.2f} MiB" in readme, f"README missing active 1M HKV GPU KV {active_kv:.2f} MiB")

    hkv_hits = int(hkv_1m["hits"])
    hkv_tot = int(hkv_1m["total_probes"])
    check(f"{hkv_hits}/{hkv_tot}" in readme, f"README missing exact 1M HKV recall {hkv_hits}/{hkv_tot}")
    check(f"{hkv_1m['peak_gpu_gib']:.2f} GiB" in readme, f"README missing exact 1M HKV peak_gpu_gib {hkv_1m['peak_gpu_gib']:.2f} GiB")
    check(f"{hkv_1m['prefill_tok_s']:.1f} tok/s" in readme, f"README missing exact 1M HKV prefill_tok_s {hkv_1m['prefill_tok_s']:.1f} tok/s")
    check(f"{stock_1m['peak_gpu_gib']:.2f} GiB" in readme, f"README missing exact 1M Stock peak_gpu_gib {stock_1m['peak_gpu_gib']:.2f} GiB")

    # Require sustained live-refresh decode at all 3 cadences (ri=32, 16, 1)
    sd = hkv_1m.get("sustained_decode_1m", {})
    for rk in ("refresh_32", "refresh_16", "refresh_1"):
        check(rk in sd, f"1M receipt missing sustained_decode_1m.{rk}")
        if rk in sd:
            tps = float(sd[rk]["sustained_decode_tok_s"])
            check(f"{tps:.1f} tok/s" in readme, f"README missing 1M sustained decode {rk}: {tps:.1f} tok/s")

    # Block stale 1M/KV overclaims
    for forbidden in ("2,560.0×", "2,560×", "1.70× faster", "3,425×", "280.5 MiB", "29.2×", "3.7×", "86.04%", "35.20%", "0.8637", "18.9 ms/group", "1.38×", "DeepSeek-V4"):
        check(forbidden not in readme, f"README still contains stale/disallowed claim: {forbidden!r}")

    # 2. Phase-9 Verification receipt (KL/PPL, Qwen3 256K, single-group offload simulation)
    p9 = _load(reports, "phase9_groundbreaking_receipt.json")
    q3_256 = p9["qwen3_30b_256k_layerwise_nvme"]
    q3_tot = int(q3_256.get("total_probes", q3_256.get("n_probes", 8)))
    check(f"{q3_256['hits']}/{q3_tot}" in readme, f"README missing Qwen3-30B 256K recall {q3_256['hits']}/{q3_tot}")
    check(f"{q3_256['decode_tok_s']:.1f}" in readme, f"README missing Qwen3-30B 256K decode {q3_256['decode_tok_s']:.1f}")
    for ctx_k in ("32768", "65536"):
        row = p9["qwen4_long_context_kl"][ctx_k]
        check(f"{row['kl_nats']:.4f}" in readme, f"README missing Qwen4 {ctx_k} KL {row['kl_nats']:.4f}")

    off = p9["offload_head_to_head"]["horizonkv_nvme_box_bound_l4"]
    check(f"{off['bytes_read_per_query_mib']:.1f} MiB" in readme, f"README missing offload sim {off['bytes_read_per_query_mib']:.1f} MiB")
    check(f"{off['io_reduction_vs_full_offload_x']:.1f}×" in readme, f"README missing offload sim {off['io_reduction_vs_full_offload_x']:.1f}×")
    check(f"{off['io_reduction_vs_shadowkv_x']:.1f}×" in readme, f"README missing offload sim {off['io_reduction_vs_shadowkv_x']:.1f}×")
    check(f"{off['top32_exact_recall_pct']:.2f}%" in readme, f"README missing offload sim recall {off['top32_exact_recall_pct']:.2f}%")
    check(f"{off['single_group_nvme_query_ms']:.2f}" in readme, f"README missing offload sim {off['single_group_nvme_query_ms']:.2f} ms/group")
    check("single-group" in readme.lower() or "single group" in readme.lower(), "README must disclose single-group simulation methodology")

    # 3. Anti-saturation & query-latency honesty checks
    anti = _load(reports, "phase7_anti_saturation_receipt.json")
    nvme500 = _load(reports, "phase8_nvme_l4_500_receipt.json")
    t500 = anti["densities"]["500"]["Teacher full-KV (bf16)"]
    n500 = nvme500["densities"]["500"]["HKV+L4-NVMe (O(1) GPU+Host RAM)"]
    check("891.6" not in readme, "README still contains cross-receipt 891.6 tok/s Teacher prefill for N=500")
    check(f"{n500['query_s_total']:.2f}" in readme or f"{n500['query_s_total']:.1f}" in readme, f"README omits N=500 NVMe query time ({n500['query_s_total']} s)")
    check(f"{t500['query_s_total']:.2f}" in readme or f"{t500['query_s_total']:.1f}" in readme, f"README omits N=500 Teacher query time ({t500['query_s_total']} s)")

    # 4. Qwen3-30B strict prose ΔPPL honesty check (both 2304 and 8192 must appear)
    q3 = _load(reports, "phase8_qwen3_30b_moe_receipt.json")
    for ctx_k in ("2304", "8192"):
        dppl = q3["prose_strict_chunk1"][ctx_k]["delta_ppl_pct"]
        check(f"+{dppl:.2f}%" in readme, f"README omits Qwen3-30B strict prose ΔPPL +{dppl:.2f}% ({ctx_k})")

    # 5. DeepSeek MLA layerwise recall speed honesty check
    mla_r = _load(reports, "phase9_deepseek_mla_receipt.json")
    mla_64k = mla_r["recall_nvme_l4"]["65536"]
    check(f"{mla_64k['prefill_tok_s']:.1f}" in readme, f"README omits DeepSeek MLA 64K layerwise prefill speed ({mla_64k['prefill_tok_s']:.1f} tok/s)")

    # 6. Multi-file repo lookup benchmark check (if receipt present)
    ca_path = reports / "phase9_coding_agent_qwen4_64k_receipt.json"
    if ca_path.exists():
        ca = json.loads(ca_path.read_text())
        s_llm = ca.get("modes", {}).get("streamingllm", {})
        if s_llm:
            check(float(s_llm.get("peak_gpu_mib", 0.0)) < 45000.0, f"Coding receipt streamingllm peak_gpu_mib contaminated ({s_llm.get('peak_gpu_mib')} MiB)")
        hk_ca = ca.get("modes", {}).get("horizonkv", {})
        if hk_ca and "phase9_coding_agent_qwen4_64k_receipt.json" in readme:
            check(f"{hk_ca['exact_pass']}/{hk_ca['total_questions']}" in readme, "README missing coding receipt exact_pass")
            check(f"{hk_ca['prefill_tok_s']:.1f}" in readme, "README missing coding receipt HKV prefill_tok_s")

    # 7. Llama 1M receipt honesty (if referenced, must disclose 0/8 recall and 16.48 GiB Host RAM)
    if "phase7_1m_proof_receipt.json" in readme:
        check("0/8" in readme, "README cites phase7_1m_proof_receipt.json without disclosing 0/8 recall")
        check("16.48 GiB" in readme, "README cites phase7_1m_proof_receipt.json without disclosing 16.48 GiB Host RAM")

    # 8. Llama Phase-7 prose honesty: must NOT mislabel %ΔNLL (+4.29%) as ΔPPL
    check("ΔPPL (`2.3K / 8K / 32K`" not in readme, "README mislabels Llama Phase-7 %ΔNLL as ΔPPL")

    # 9. vLLM quickstart snippet validity + stale test count checks
    for block in re.findall(r"```python\n(.*?)```", readme, flags=re.S):
        if 'mode="dc_box_demand"' in block or "mode='dc_box_demand'" in block:
            check(
                "allow_external_demand_attention=True" in block,
                "README vLLM snippet uses mode='dc_box_demand' without allow_external_demand_attention=True",
            )
    for stale_tc in ("59 tests", "9/9 unit", "6/6 CPU"):
        check(stale_tc not in readme, f"README has stale test count {stale_tc!r}")

    # 10. All relative markdown links in README must resolve to existing files
    for target in re.findall(r"\]\(([^)]+)\)", readme):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        clean = target.split("#", 1)[0]
        if clean:
            check((repo_root / clean).exists(), f"Broken relative link in README: {target}")

    # 11. Prior-art completeness check
    for cite in ("Quest", "ArkVale", "OasisKV", "BasinKV", "oMLX", "LMCache", "FlexGen", "ShadowKV"):
        check(cite in readme, f"README Prior Art missing required citation: {cite}")

    return errors


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    errs = verify_all(root)
    if errs:
        print(f"RECEIPT VERIFICATION FAILED ({len(errs)} issues):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print("ALL RECEIPT & README CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
