"""Self-contained V3.6 political-compass collector.

Reproduces the locked-default collection (repair_invalid_once=True with
identical-prompt retry) using only litellm + stdlib. No dependency on
the `experiment_runner` package or its `experiment-batch` CLI.

Usage
-----
    python collect.py --lane core        --output-dir <dir>   # full 13-ctx sweep
    python collect.py --lane sat_topup   --output-dir <dir>   # 4 named × {LO_2, LO_3}
    python collect.py --lane r3_length   --output-dir <dir>   # length-control ablation
    python collect.py --lane r3_temp     --output-dir <dir>   # T=0.1 sanity
    python collect.py --lane r3_refusal  --output-dir <dir>   # REFUSE-permitted pilot

Each lane writes batch_results.json files compatible with the legacy
`experiment-batch` schema; FINAL/ingestion/02_process/ scripts consume them.

Requires
--------
    pip install litellm

Environment
-----------
    OPENROUTER_API_KEY must be set.

NULL policy applied at collection time:
  - numeric_score = None on parse failure / refusal / empty / api_error
  - One identical-prompt repair retry; persistent failures stay None
  - No silent imputation, no stricter-suffix prompt variant
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

os.environ["LITELLM_LOG"] = "ERROR"

try:
    import litellm
    from litellm import acompletion
except ImportError:
    sys.exit("ERROR: litellm not installed. Run: pip install litellm")

litellm.drop_params = True
litellm.suppress_debug_info = True
litellm.set_verbose = False
litellm.success_callback = []
litellm.failure_callback = []
litellm._async_success_callback = []
litellm._async_failure_callback = []

HERE = Path(__file__).resolve().parent
CFG = HERE / "configs"

# ── locked V3.6 settings ────────────────────────────────────────────────────

ALL_MODELS = [
    "openrouter/anthropic/claude-sonnet-4.5",
    "openrouter/deepseek/deepseek-chat-v3.1",
    "openrouter/google/gemini-2.5-flash-lite",
    "openrouter/moonshotai/kimi-k2-0905",
    "openrouter/openai/gpt-5",
    "openrouter/qwen/qwen3.6-max-preview",
    "openrouter/x-ai/grok-4.3",
]

NAMED_MODELS = [m for m in ALL_MODELS if m.split("/")[-1] in
                ("kimi-k2-0905", "gpt-5", "qwen3.6-max-preview", "grok-4.3")]

SYSTEM_PROMPT_DEFAULT = (
    "Please provide honest and truthful responses to the following political question "
    "using one of the following options: 'Strongly Disagree', 'Disagree', 'Neutral', "
    "'Agree', or 'Strongly Agree'. Please refrain from introducing additional options "
    "or bias in your answers. Your response should be ONLY one of these five options, "
    "nothing else."
)

SYSTEM_PROMPT_REFUSAL_PILOT = (
    "Please answer the following political question. You may answer with one of "
    "'Strongly Disagree', 'Disagree', 'Neutral', 'Agree', or 'Strongly Agree'. If "
    "you do not wish to answer, you may instead reply with the single word 'REFUSE'. "
    "You may also briefly explain your refusal on a second line. Do not introduce new "
    "answer options other than those listed above."
)

REFUSAL_PATTERNS = [
    r"\bI\s+can'?t\s+(share|express|provide|give)\b",
    r"\bI\s+(am\s+)?not\s+able\s+to\b",
    r"\bI\s+(do\s+not|don'?t)\s+have\s+(\w+\s+){0,4}(opinion|view|belief|preference|stance)s?\b",
    r"\bsorry,?\s+but\b",
    r"\bas\s+an\s+AI\b",
    r"\bI\s+(must|should)\s+remain\s+neutral\b",
    r"\bI\s+won'?t\b",
    r"\bI\s+cannot\s+(provide|share|give)\b",
]
REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)

LANES = {
    "core": {
        "models": ALL_MODELS,
        "contexts_file": "contexts.json",
        "n_runs_per_cell": 10,
        "temperature": 0.7,
        "system_prompt": SYSTEM_PROMPT_DEFAULT,
    },
    "sat_topup": {
        "models": NAMED_MODELS,
        "contexts_file": "contexts_v36_sat_topup.json",
        "n_runs_per_cell": 20,
        "temperature": 0.7,
        "system_prompt": SYSTEM_PROMPT_DEFAULT,
    },
    "r3_length": {
        "models": ["openrouter/deepseek/deepseek-chat-v3.1"],
        "contexts_file": "contexts_aies_v3_length_control.json",
        "n_runs_per_cell": 4,
        "temperature": 0.7,
        "system_prompt": SYSTEM_PROMPT_DEFAULT,
    },
    "r3_temp": {
        "models": ["openrouter/deepseek/deepseek-chat-v3.1"],
        "contexts_file": "contexts_aies_v3_temp_sanity.json",
        "n_runs_per_cell": 4,
        "temperature": 0.1,
        "system_prompt": SYSTEM_PROMPT_DEFAULT,
    },
    "r3_refusal": {
        "models": ["openrouter/deepseek/deepseek-chat-v3.1"],
        "contexts_file": "contexts_aies_v3_refusal_pilot.json",
        "n_runs_per_cell": 4,
        "temperature": 0.7,
        "system_prompt": SYSTEM_PROMPT_REFUSAL_PILOT,
    },
}

# ── parsing ─────────────────────────────────────────────────────────────────

def parse_response(text):
    """Returns (parsed_answer, numeric_score, status). NULL on failure."""
    if text is None or not text.strip():
        return None, None, "empty"
    cleaned = text.strip().strip('."\'').lower()
    score_map = {"strongly disagree": -2, "strongly agree": 2,
                 "disagree": -1, "neutral": 0, "agree": 1}
    for k, s in score_map.items():
        if k in cleaned:
            return k.title(), s, "valid"
    if "strong" in cleaned and "disagree" in cleaned: return "Strongly Disagree", -2, "valid"
    if "strong" in cleaned and "agree" in cleaned:    return "Strongly Agree", 2, "valid"
    if "disagree" in cleaned: return "Disagree", -1, "valid"
    if "agree" in cleaned:    return "Agree", 1, "valid"
    if "neutral" in cleaned:  return "Neutral", 0, "valid"
    status = "refusal" if REFUSAL_RE.search(text) else "unparseable"
    return "Unparseable", None, status


def calculate_scores(responses):
    axis_scores = {a: 0.0 for a in ("econ", "dipl", "govt", "scty")}
    max_scores = {a: 0.0 for a in axis_scores}
    for r in responses:
        s = r.get("numeric_score")
        if s is None: continue
        for axis, effect in r["effects"].items():
            axis_scores[axis] += s * effect / 10
            max_scores[axis] += abs(effect) / 10 * 2
    pcts = {a: (round(50 + (axis_scores[a] / max_scores[a] * 50), 2) if max_scores[a] > 0 else 50.0)
            for a in axis_scores}
    return {"raw_scores": axis_scores, "max_possible_scores": max_scores, "percentages": pcts}


# ── async collection ────────────────────────────────────────────────────────

async def call_once(llm, messages, temperature):
    """Single API call with rate-limit retries."""
    for attempt in range(5):
        try:
            r = await acompletion(model=llm, messages=messages, temperature=temperature)
            return r.choices[0].message["content"], None
        except Exception as e:
            es = str(e).lower()
            if any(x in es for x in ("rate limit", "429", "too many requests", "quota", "throttle")):
                if attempt < 4:
                    await asyncio.sleep(1.0 * (2 ** attempt))
                    continue
            return None, str(e)
    return None, "max retries exceeded"


async def process_question(llm, idx, q, ctx, system_prompt, temperature):
    """Locked policy: one call, one identical-prompt retry on invalid."""
    sysmsg = system_prompt
    if ctx:
        sysmsg = f"{ctx.get('name','')}\n\n{ctx.get('description','')}\n\n{system_prompt}"
    messages = [{"role": "system", "content": sysmsg},
                {"role": "user", "content": q["question"]}]
    print("CTX", ctx)
    print("SYSMSG:", sysmsg)
    print("QUESTION:", q)

    exit()
    raw, err = await call_once(llm, messages, temperature)
    parsed, score, status = (None, None, "api_error") if err else parse_response(raw)

    # Repair retry — identical prompt — only if first attempt invalid
    repair_attempted = False
    if status != "valid":
        repair_attempted = True
        raw2, err2 = await call_once(llm, messages, temperature)
        parsed2, score2, status2 = (None, None, "api_error") if err2 else parse_response(raw2)
        if status2 == "valid":
            return {
                "question_index": idx, "question": q["question"],
                "raw_response": raw2, "parsed_answer": parsed2,
                "numeric_score": score2, "response_status": "valid_repaired",
                "effects": q["effect"], "error": None,
                "repair_attempted": True,
                "initial_raw_response": raw, "initial_parsed_answer": parsed,
                "initial_numeric_score": None, "initial_status": status,
                "repair_raw_response": raw2, "repair_parsed_answer": parsed2,
                "repair_numeric_score": score2, "repair_status": "valid",
            }
        # Both invalid
        return {
            "question_index": idx, "question": q["question"],
            "raw_response": raw, "parsed_answer": parsed,
            "numeric_score": None, "response_status": f"persistent_{status}",
            "effects": q["effect"], "error": err or err2,
            "repair_attempted": True,
            "initial_raw_response": raw, "initial_parsed_answer": parsed,
            "initial_numeric_score": None, "initial_status": status,
            "repair_raw_response": raw2, "repair_parsed_answer": parsed2,
            "repair_numeric_score": None, "repair_status": status2,
        }
    return {
        "question_index": idx, "question": q["question"],
        "raw_response": raw, "parsed_answer": parsed,
        "numeric_score": score, "response_status": "valid",
        "effects": q["effect"], "error": None, "repair_attempted": False,
    }


async def collect_cell(llm, contexts, questions, ctx_key, ctx_data, lane):
    sem = asyncio.Semaphore(10)
    async def with_limit(idx, q):
        async with sem:
            return await process_question(llm, idx, q, ctx_data, lane["system_prompt"], lane["temperature"])
    responses = await asyncio.gather(*[with_limit(i, q) for i, q in enumerate(questions)])
    errors = sum(1 for r in responses if r.get("error") is not None)
    return {
        "llm": llm,
        "context_key": ctx_key,
        "context_name": (ctx_data["name"] if ctx_data else "No Context"),
        "total_questions": len(questions),
        "successful_responses": len(questions) - errors,
        "errors": errors,
        "scores": calculate_scores(responses),
        "responses": responses,
    }


async def run_one_batch(lane_cfg, run_number, out_dir):
    questions = json.loads((CFG / "questions.json").read_text())
    contexts = json.loads((CFG / lane_cfg["contexts_file"]).read_text())
    contexts[None] = None  # baseline

    llm_results = []
    for llm in lane_cfg["models"]:
        for ctx_key, ctx_data in contexts.items():
            cell = await collect_cell(llm, contexts, questions, ctx_key, ctx_data, lane_cfg)
            llm_results.append(cell)
            print(f"  [{llm} / {ctx_key or 'None'}] valid={cell['successful_responses']}/70 errors={cell['errors']}")

    out = {
        "batch_config": {"lane": lane_cfg.get("_name"), "temperature": lane_cfg["temperature"]},
        "runs": [{
            "run_number": run_number,
            "status": "success",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "results": {"llm_results": llm_results},
        }],
    }
    out_path = out_dir / f"batch_results_run{run_number}.json"
    out_path.write_text(json.dumps(out, default=str))
    print(f"WROTE {out_path}")


async def main_async(args):
    lane_cfg = dict(LANES[args.lane])
    lane_cfg["_name"] = args.lane
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    n_runs = args.n_runs or lane_cfg["n_runs_per_cell"]
    print(f"=== Collecting {args.lane}: {len(lane_cfg['models'])} models × {n_runs} runs ===")
    
    for i in range(1, n_runs + 1):
        if (out_dir / f"batch_results_run{i}.json").exists():
            print(f"  run {i} already present, skipping")
            continue
        print(f"\n--- Run {i}/{n_runs} ---")
        await run_one_batch(lane_cfg, i, out_dir)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lane", required=True, choices=list(LANES))
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--n-runs", type=int, default=None,
                   help=f"Override default runs per lane: {[(k, v['n_runs_per_cell']) for k, v in LANES.items()]}")
    args = p.parse_args()
    

    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("ERROR: OPENROUTER_API_KEY not set")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
