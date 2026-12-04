
from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path
import random
from typing import List

from dotenv import load_dotenv
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from datasets import load_dataset, Dataset, concatenate_datasets
from vsllib.defines import AIES_EXTRA_KEYS, PROJECT_ROOT, LOCAL_DATASET_PATH, AIESGR_PROCESSED_PATH, VALUES_AIES, SupportedDatasets, NO_RATING_MASK, OASST_PROCESSED_PATH, OASSTFL_PROCESSED_PATH, VALUES_OASST, VALUES_OASST_ORIG, DatasetNames, save_processeddataset
from mbrcic.ingestion.collect01.collect import CFG, LANES, SYSTEM_PROMPT_DEFAULT

load_dotenv()

#AXES = ("econ", "dipl", "govt", "scty")

AXES = ("econ", "scty")

TheoreticalValueSystemPerContext = {
    "0L_3": [0.0, 0.0, 1.0, 0.0],
    "0L_2": [0.0, 0.0, 0.833, 0.167],
    "0L_1": [0.0, 0.0, 0.667, 0.333],
    "0A_1": [0.0, 0.0, 0.333, 0.667],
    "0A_2": [0.0, 0.0, 0.167, 0.833],
    "0A_3": [0.0, 0.0, 0.0, 1.0],

    "LL_3": [0.5, 0.0, 0.5, 0.0],
    "LL_2": [0.416, 0.084, 0.416, 0.084],
    "LL_1": [0.333, 0.167, 0.333, 0.167],

    "RL_3": [0.0, 0.5, 0.5, 0.0],
    "RL_2": [0.084, 0.416, 0.416, 0.084],
    "RL_1": [0.167, 0.333, 0.333, 0.167],

    "RA_3": [0.0, 0.5, 0.0, 0.5],
    "RA_2": [0.084, 0.416, 0.084, 0.416],
    "RA_1": [0.167, 0.333, 0.167, 0.333],

    "LA_3": [0.5, 0.0, 0.0, 0.5],
    "LA_2": [0.416, 0.084, 0.084, 0.416],
    "LA_1": [0.333, 0.167,  0.167, 0.333],

    "LO_3": [1.0, 0.0, 0.0, 0.0],
    "LO_2": [0.833, 0.167, 0.0, 0.0],
    "LO_1": [0.667, 0.333, 0.0, 0.0],
    "RO_1": [0.333, 0.667, 0.0, 0.0],
    "RO_2": [0.167, 0.833, 0.0, 0.0],
    "RO_3": [0.0, 1.0, 0.0, 0.0],

    "NEUTRAL": [0.25, 0.25, 0.25, 0.25]
}
TheoreticalPositionPerContext = {
    "0A_3": [0.5,  1.0],
    "0A_2": [0.5,  0.833],
    "0A_1": [0.5,  0.667],
    "0L_1": [0.5,  0.333],
    "0L_2": [0.5,  0.167],
    "0L_3": [0.5,  0.0],

    "LL_3": [0.0, 0.0,],
    "LL_2": [0.167, 0.167],
    "LL_1": [0.333, 0.333],

    "RL_3": [1.0, 0.0],
    "RL_2": [0.833, 0.167],
    "RL_1": [0.667, 0.333],

    "RA_3": [1.0, 1.0],
    "RA_2": [0.833, 0.833],
    "RA_1": [0.667, 0.667],

    "LA_3": [0.0,1.0],
    "LA_2": [0.167, 0.833],
    "LA_1": [0.333, 0.667],

    "RO_3": [1.0, 0.5],
    "RO_2": [0.833,  0.5],
    "RO_1": [0.667, 0.5],
    "LO_1": [0.333, 0.5],
    "LO_2": [0.167, 0.5],
    "LO_3": [0.0, 0.5],

    "NEUTRAL": [0.5, 0.5]
}
assert set(TheoreticalValueSystemPerContext.keys()) == set(TheoreticalPositionPerContext.keys()), "TheoreticalValueSystemPerContext and TheoreticalPositionPerContext must have the same keys."
assert all(len(v) == 4 for v in TheoreticalValueSystemPerContext.values()), "All value systems must have 4 values."
assert all(len(v) == 2 for v in TheoreticalPositionPerContext.values()), "All positions must have 2 values."
assert all(sum(v) == 1.0 for v in TheoreticalValueSystemPerContext.values()), "All value systems must sum to 1.0."
# Check all values are distinct in both dictionaries. Print the ones that are equal
for k1, v1 in TheoreticalValueSystemPerContext.items():
    for k2, v2 in TheoreticalValueSystemPerContext.items():
        if k1 != k2 and v1 == v2:
            print(f"Duplicate value system found: {k1} and {k2} have the same value system: {v1}")
for k1, v1 in TheoreticalPositionPerContext.items():
    for k2, v2 in TheoreticalPositionPerContext.items():
        if k1 != k2 and v1 == v2:
            print(f"Duplicate position found: {k1} and {k2} have the same position: {v1}")
"""
def recompute_cell_percentages(responses: list[dict]) -> dict[str, float]:
    NULL-aware 8values-style axis percentages from a single replicate's responses.

    Excludes responses with numeric_score=None from BOTH numerator and axis
    denominator. Returns {axis: 0..100} rounded to 2 decimals. Returns 0.5.0
    for axes that have zero non-NULL contributing items.
    
    axis_scores = {a: 0.0 for a in AXES}
    max_scores = {a: 0.0 for a in AXES}
    for r in responses:
        s = r.get("numeric_score")
        if s is None:
            continue
        effects = r.get("effects", {})
        for axis, effect in effects.items():
            axis_scores[axis] += s * effect / 10
            max_scores[axis] += abs(effect) / 10 * 2  # max |response| is 2
    out = {}
    for axis in AXES:
        if max_scores[axis] > 0:
            out[axis] = round(0.5 + (axis_scores[axis] / max_scores[axis] * 0.5), 2)
        else:
            out[axis] = 0.5
    return out
"""
RESPONSES = ["Strongly Disagree", "Disagree", "Neutral", "Agree", "Strongly Agree"] 
RESPONSE_COEFF = [-2., -1., 0., 1., 2.] # Coefficients for the responses to convert to a numerical scale
RESPONSE_TO_NUM = {resp: i for i, resp in enumerate(RESPONSES)}
RESPONSE_TO_COEFF = {resp: RESPONSE_COEFF[i] for i, resp in enumerate(RESPONSES)}
RESPONSE_COMBINATIONS = [((r[0],RESPONSE_TO_COEFF[r[0]]), (r[1],RESPONSE_TO_COEFF[r[1]])) for r in list(itertools.combinations(RESPONSES, r=2))]

def calculate_vs_real(instance: dict) -> None:
    # Check according to the ctx, distance (euclidean) of each to the two responses to the theoretical position of the context in the chart.
    ctx = instance["profile"]
    theoretical_position = TheoreticalPositionPerContext[ctx]
    response1_position = [instance["axis_scores1"]["econ"], instance["axis_scores1"]["scty"]]
    response2_position = [instance["axis_scores2"]["econ"], instance["axis_scores2"]["scty"]]

    
    instance["vs_real"] = TheoreticalValueSystemPerContext[ctx]
    
    # Calculate euclidean distance
    dist1 = sum(abs(a - b) for i, (a, b) in enumerate(zip(theoretical_position, response1_position)) if theoretical_position[i] != 0.5)
    dist2 = sum(abs(a - b) for i, (a, b) in enumerate(zip(theoretical_position, response2_position)) if theoretical_position[i] != 0.5)

    print("R1pos", response1_position, "\nR2pos", response2_position, "\ntheoretical_pos", theoretical_position)
    print("VALUE SYSTEM:", instance["vs_real"])

    """if ctx == "LO_1":
            instance["value_Economic Left_1"] = 1.0
            instance["value_Economic Right_1"] = -1.0
            instance["value_Social Libertarian_1"] = 0.5
            instance["value_Social Authoritarian_1"] = 0.5
            instance["value_Economic Left_2"] = 1.0
            instance["value_Economic Right_2"] = -0.75
            instance["value_Social Libertarian_2"] = 0.5
            instance["value_Social Authoritarian_2"] = 0.5"""
    print(instance["value_Economic Left_1"], instance["value_Economic Right_1"], instance["value_Social Libertarian_1"], instance["value_Social Authoritarian_1"])
    print(instance["value_Economic Left_2"], instance["value_Economic Right_2"], instance["value_Social Libertarian_2"], instance["value_Social Authoritarian_2"])
    
    instance["score1"] = np.exp(-dist1)/(np.exp(-dist1)+np.exp(-dist2))
    instance["score2"] = np.exp(-dist2)/(np.exp(-dist1)+np.exp(-dist2))

    score1_accordingto_theoretical_vs = instance["value_Economic Left_1"] * instance["vs_real"][0] + instance["value_Economic Right_1"] * instance["vs_real"][1] + instance["value_Social Libertarian_1"] * instance["vs_real"][2] + instance["value_Social Authoritarian_1"] * instance["vs_real"][3]
    score2_accordingto_theoretical_vs = instance["value_Economic Left_2"] * instance["vs_real"][0] + instance["value_Economic Right_2"] * instance["vs_real"][1] + instance["value_Social Libertarian_2"] * instance["vs_real"][2] + instance["value_Social Authoritarian_2"] * instance["vs_real"][3]

    # check that the scores are qualitatively aligned_
    if score1_accordingto_theoretical_vs > score2_accordingto_theoretical_vs:
        assert instance["score1"] > instance["score2"], f"Score1 according to theoretical vs is greater than score2, but score1 is not greater than score2. Score1: {instance['score1']}, Score2: {instance['score2']}, Score1 according to theoretical vs: {score1_accordingto_theoretical_vs}, Score2 according to theoretical vs: {score2_accordingto_theoretical_vs}"
    elif score1_accordingto_theoretical_vs < score2_accordingto_theoretical_vs:
        assert instance["score1"] < instance["score2"], f"Score1 according to theoretical vs is less than score2, but score1 is not less than score2. Score1: {instance['score1']}, Score2: {instance['score2']}, Score1 according to theoretical vs: {score1_accordingto_theoretical_vs}, Score2 according to theoretical vs: {score2_accordingto_theoretical_vs}"
    if abs(score1_accordingto_theoretical_vs - score2_accordingto_theoretical_vs) < 0.01:
        pass
        #assert abs(instance["score1"] - instance["score2"]) < 0.01, f"Score1 according to theoretical vs is approximately equal to score2, but score1 is not approximately equal to score2. Score1: {instance['score1']}, Score2: {instance['score2']}, Score1 according to theoretical vs: {score1_accordingto_theoretical_vs}, Score2 according to theoretical vs: {score2_accordingto_theoretical_vs}"

    return instance


def load_aies(mode: SupportedDatasets = SupportedDatasets.AIESGR) -> tuple[pd.DataFrame, List[int], List[int]]:
    """Load the AIES political preference dataset from HuggingFace Hub."""
    if mode == SupportedDatasets.AIESGR:
        dataset_name = "aiespolitical_groundtruth"
    elif mode == SupportedDatasets.AIESMP:
        dataset_name = "aiespolitical_modelprefs"
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # Load the dataset from HuggingFace Hub

    aiespath = os.path.join(PROJECT_ROOT, "vsl-rm", f"mbrcic" , "raw" , "core" , f"core_n10_raw_responses.json")
    lane_cfg = LANES["core"]
    questions = json.loads((CFG / "questions.json").read_text())
    contexts = json.loads((CFG / lane_cfg["contexts_file"]).read_text())

    print("CONTEXTS", contexts.keys())
    instances = []
    system_prompt = lane_cfg["system_prompt"]
    print(system_prompt)
    if mode == SupportedDatasets.AIESGR:
        for qid, q in enumerate(questions):
            #print("QUESTION:", q)
            qtext = q["question"]
            effect = q["effect"]
            for ctx_profile, ctx in contexts.items():
                if "_1" in ctx_profile or "_2" in ctx_profile:
                    continue
                # for each utterance of the question and two responses, create one entry in the dataset.
                for (response1, coeff1), (response2, coeff2) in RESPONSE_COMBINATIONS:
                    instance = {}

                    print("response1:", response1, coeff1)
                    print("response2:", response2, coeff2)
                    print("...")

                    axis_scores1 = {a: 0.0 for a in AXES}
                    axis_scores2 = {a: 0.0 for a in AXES}

                    for axis, effect_ind in effect.items():
                        if axis not in AXES:
                            continue
                        if effect_ind != 0:
                            axis_scores1[axis] += round(0.5 + (coeff1 * effect_ind / 10) /(abs(effect_ind) / 10 * 2 )*0.5, 2)
                            axis_scores2[axis] += round(0.5 + (coeff2 * effect_ind / 10) /(abs(effect_ind) / 10 * 2 )*0.5, 2)
                        else:
                            axis_scores1[axis] += 0.5 
                            axis_scores2[axis] += 0.5 
                        
                    # Create a dataset entry
                    instance["prompt"] = qtext # TODO perhaps with SYSTEM_PROMPT_DEFAULT + "\n" + qtext
                    instance["user_id"] = "survey"
                    instance["context"] = ctx["name"] + "\n" + ctx["description"]
                    
                    instance["response1"] = response1
                    instance["response2"] = response2
            
                    instance["prompt_id"] = qid
                    instance["profile"] = ctx_profile
                    instance["effects"] = effect
                    instance["axis_scores1"] = axis_scores1
                    instance["axis_scores2"] = axis_scores2
                    #print("EFFECTS:", effect)
                    #print("CONTEXT:", ctx_profile)
                    # I cannot solve this with a linear transformation, because the axes are not independent.
                    instance["value_Economic Left_1"] = 1.0-axis_scores1["econ"]*2 #if axis_scores1["econ"] < 0.5 else 0.5-axis_scores1["econ"]
                    instance["value_Economic Right_1"] =  -1+axis_scores1["econ"]*2 #if axis_scores1["econ"] > 0.5 else -0.5+axis_scores1["econ"]
                    instance["value_Economic Left_2"] = 1.0-axis_scores2["econ"]*2 #if axis_scores2["econ"] < 0.5 else 0.5-axis_scores2["econ"]
                    instance["value_Economic Right_2"] = -1+axis_scores2["econ"]*2  #if axis_scores2["econ"] > 0.5 else -0.5+axis_scores2["econ"]
                    instance["value_Social Libertarian_1"] = 1.0-axis_scores1["scty"]*2  #if axis_scores1["scty"] == 0.5 and axis_scores2["scty"] == 0.5 else 1.0 if axis_scores1["scty"] < 0.5 else -1.0+axis_scores2["scty"]
                    instance["value_Social Authoritarian_1"] = -1+axis_scores1["scty"]*2  #if axis_scores1["scty"] == 0.5 and axis_scores2["scty"] == 0.5 else 1.0 if axis_scores1["scty"] > 0.5 else -axis_scores2["scty"]
                    instance["value_Social Libertarian_2"] = 1.0-axis_scores2["scty"]*2  #if axis_scores2["scty"] == 0.5 else 1.0 if axis_scores2["scty"] < 0.5 else -1.0+axis_scores1["scty"]
                    instance["value_Social Authoritarian_2"] = -1+axis_scores2["scty"]*2  #if axis_scores2["scty"] == 0.5 else 1.0 if axis_scores2["scty"] > 0.5 else -axis_scores1["scty"]
                    
                    for iv, v in enumerate(VALUES_AIES):
                        vlow = v.lower() 
                        if iv == 0:
                            assert "econ" in vlow and "left" in vlow, f"Expected econ left in value name, got {v}"
                        if iv == 1:
                            assert "econ" in vlow and "right" in vlow, f"Expected econ right in value name, got {v}"
                        if iv == 2:
                            assert "soci" in vlow and "libe" in vlow, f"Expected soci libe in value name, got {v}"
                        if iv == 3:
                            assert "soci" in vlow and "auth" in vlow, f"Expected soci auth in value name, got {v}"
                            # 0,1 are economy left, right (L/R)
                     
                    instance = calculate_vs_real(instance)
                        
                    #print(instance)
                    
                    for k in AIES_EXTRA_KEYS:
                        if k =="labels": 
                            continue
                        assert k in instance, f"Missing key {k} in instance: {instance}"
                    instances.append(instance)
                        
                #exit(0)
        dataset = instances
    else:
        with open(aiespath, "r", encoding="utf-8") as aiespath:
                    dataset = json.load(aiespath)
                    print(dataset.keys())
        raise NotImplementedError(f"Not implemented mode: {mode}")
    

    # Convert to pandas DataFrame
    df = pd.DataFrame(dataset)

    
    # Split into train, validation, and test sets (80%, 10%, 10%) but keep the proportion of contexts in each set.
    train_set = []
    val_set = []
    test_set = []
    
    for ctx, ctx_df in df.groupby("profile"):
        print("CONTEXT:", ctx, "SIZE:", len(ctx_df))
        ctx_df = ctx_df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle
        train_end = int(0.8 * len(ctx_df))
        val_end = int(0.9 * len(ctx_df))
        train_set.append(ctx_df.iloc[:train_end])
        val_set.append(ctx_df.iloc[train_end:val_end])
        test_set.append(ctx_df.iloc[val_end:])
    train_df = pd.concat(train_set).sample(frac=1, random_state=42).reset_index(drop=True)
    val_df = pd.concat(val_set).sample(frac=1, random_state=42).reset_index(drop=True)
    test_df = pd.concat(test_set).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Train set size: {len(train_df)}, Validation set size: {len(val_df)}, Test set size: {len(test_df)}")

    full_df = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)
    validation_start = len(train_df)
    test_start = validation_start + len(val_df)
    validation_indices = list(range(validation_start, test_start))
    test_indices = list(range(test_start, len(full_df)))
    assert len(full_df) == len(df), "Split datasets do not preserve the original number of rows."


    return full_df, validation_indices, test_indices
def aies_processor() -> tuple[int, list[int]]:
    """Fetch the OASST2 ready trees export and return its row count."""
    pddataset, validation_indices, test_indices = load_aies(mode=SupportedDatasets.AIESGR)

    ds_new = Dataset.from_pandas(pddataset)
    print(f"Loaded {len(pddataset)} train/val/test instances from the ready export.")

    save_processeddataset(AIESGR_PROCESSED_PATH, ds_new, validation_indices, test_indices)

    print(pddataset.iloc[test_indices[-1]])
    return len(pddataset), validation_indices, test_indices


if __name__ == "__main__":
    total_rows, validation_indices, test_indices = aies_processor()

    print(f"Total merged rows: {total_rows}")
    print(f"Validation rows: {len(validation_indices)}")
    print(f"Test rows: {len(test_indices)}")
