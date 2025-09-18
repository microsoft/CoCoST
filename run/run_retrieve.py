# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import argparse
import os
import re

# disable tensorflow logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import json
import time

import openai
import torch
from tqdm import trange
from pathlib import Path
from run.ds1000 import DS1000Dataset, check_version

from llm_api.run import LLMClient

from run_inference import gpt4_call


codex_name_mapping = {
    "codex-cushman": "code-cushman-001",
    "codex002": "code-davinci-002",
    "codex001": "code-davinci-001",
}


def normalize(raw_text: str):
    # replace the html symbols '<' '>' '&'
    if "&lt;" in raw_text:
        raw_text = raw_text.replace("&lt;", "<")
    if "&gt;" in raw_text:
        raw_text = raw_text.replace("&gt;", ">")
    if "&amp;" in raw_text:
        raw_text = raw_text.replace("&amp;", "&")

    return raw_text


CURRENT_KEY_ID = 0

# global model, tokenizer for inference, see `incoder_inference`
model = None
tokenizer = None


system="""
Help me with the following problem, You need to write python code to solve the following problem. Please plan the steps you would need to take and write each step as a query. I can help you to search for relevant information online, if the query needs to be searchable, mark <search>. I can help you with google search through which you can search for real time information, python library document, error reporting information etc.    

Please return the queries that need to be searched in google.                   
+ First, [PLAN] plan the steps you would need to take and write each step as a query. Then, [SEARCH] list the query from [PLAN] that need to search.            
+ You only need to plan that can complete the code snippet. You do not need to plan the codes before BEGIN SOLUTION block.        
+ You can search for real-time information, python library documents, error messages, common usage, and other information.                   
+ Don't return duplicate query with similar semantics, return different queries.                          
+ Don't tag to search simple query that can be solved by yourself, return the most critical queries.   

"""
example=[
        {
            "role":"user",
            "content":"""
Problem:
I have a list of lists as follows: [["Time","Type"],["12:23","a"],["3:23","a"],["22:14","b"],["None","c"]]. Convert it to a DataFrame, sort it, and then delete the earliest row.


A:
<code>
import pandas as pd


data = [["Time","Type"],["12:23","a"],["3:23","a"],["22:14","b"],["None","c"]]
</code>
result = ... # put solution in this variable
BEGIN SOLUTION
<code>"""
        },
        {
            "role":"assistant",
            "content":"""
[PLAN]
1. Convert the list to a DataFrame, and set the column names.
2. Convert the 'Time' column with None value to a time format.
3. Sort the DataFrame.
4. Delete the first row.

[SEARCH]
1. No need to search.
2. Need to search, and the search query is <search> pandas convert a column with None value to a time format </search>
3. No need to search.
4. Need to search, and the search query is <search> pandas delete the first row </search>
"""
        }]

llm_client = LLMClient()


def get_query(path: Path,problem:str, args=None):
    """
    get query from path
    """
    response = gpt4_call(
            problem,system=system, example=example,
            args=args)

    content=response["choices"][0]["text"] if args.basemodel_source == "excelllm" else response["choices"][0]["message"]["content"]
    with open(path/"plan.json", "w") as f:
        json.dump(content, f)     
    

def model_inference(output_dir: Path, prefix: str, suffix: str = None, args=None):
    """
    provide an interface for different models to use this inference framework
    """
    global model, tokenizer
    os.makedirs(output_dir, exist_ok=True)
    if "gpt" in args.model:
        get_query(output_dir,prefix, args)
        # gpt4_inference(output_dir, prefix, suffix)
    else:
        # put your model's interface here
        pass


def inference(ds1000: DS1000Dataset, args):
    """
    A function for model inference

    Input:
    `ds1000` is a `DS1000Dataset` object
    """
    prompts = []
    for lib in ds1000.libs:
        for problem_id in trange(len(ds1000[lib])):
            prefix = ""
            suffix = ""
            insert_flag = False
            first_line_flag = True
            # extract prefix and suffix of the prompt
            for line in ds1000[lib][problem_id]["prompt"].split("\n"):
                if "[insert]" in line:
                    insert_flag = True
                    continue
                if first_line_flag:
                    first_line_flag = False
                else:
                    line = "\n" + line
                if not insert_flag:
                    prefix += line
                else:
                    suffix += line
            output_path=(args.output_dir
                / args.model
                / lib
                / args.mode
                / ("q" + str(problem_id)))
            if (not args.overwrite_output_dir) and os.path.exists(output_path/"online_search_results.json") and os.path.exists(output_paht/"query.json"):
                continue
            if args.basemodel_source != "export":
                prompt=model_inference(
                    output_path,
                    prefix,
                    suffix,
                    args,
                )
            else:
                prompts.append({"system": system, "example":example,"prompt":prefix})
    os.makedirs(args.output_dir/args.model, exist_ok=True)
    if args.basemodel_source == "export":
        with open(args.output_dir/args.model/f"prompts.jsonl", "w") as f:
            for prompt in prompts:
                f.write(json.dumps(prompt) + "\n")


if __name__ == "__main__":
    check_version()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="gpt4",
        choices=["codex-cushman", "codex001", "codex002", "incoder-1B", "gpt4","gpt-35-turbo-16k-0613","gpt-4-turbo","gpt-4-32k-0613", \
                 "Llama-2-7b-hf", "Llama-2-13b-hf", "Llama-2-70b-hf", "starcoder"],
        help="Type of Codex Model to run",
    )
    parser.add_argument(
        "--basemodel_source",
        type=str,
        default="azure",
        choices=["azure","excelllm","export"],
        help="Where will we run base model",
    )
    parser.add_argument(
        "--mode", type=str, default="Completion", choices=["Insertion", "Completion"]
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="gpt4_retrieve_outputs_1205",
        help="Path to which the Codex responses will be cached at",
    )
    parser.add_argument(
        "--source_dir",
        type=str,
        default="./ds1000_data",
        help="Path to the downloaded DS-1000 data",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1,
        help="Number of Codex samples to draw for one question.",
    )
    parser.add_argument(
        "--overwrite_output_dir",
        action="store_true",
        default=False,
        help="By default will skip cached samples; Turn on this flag to overwrite the existing caches.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperature of the Codex sampling distribtuion.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Top-p cutoff of the Codex sampling distribtuion",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=1024,
        help="Number of maximum tokens for Codex to generate",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Number of requests to issue at one time",
    )
    parser.add_argument(
        "--libs",
        type=str,
        nargs="+",
        default="all",
        help="Specify the subset of DS-1000 to run on. e.g., specifying `--libs Numpy Pandas` will only inference on the Numpy and Pandas split of DS-1000",
    )
    args = parser.parse_args()
    args.output_dir = Path(args.output_dir)
    args.source_dir = Path(args.source_dir)
    if args.model == "incoder-1B":
        from transformers import AutoTokenizer, AutoModelForCausalLM

        rank = int(os.environ.get("LOCAL_RANK", 0))
        model_str = "facebook/incoder-1B"
        tokenizer = AutoTokenizer.from_pretrained(model_str)
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
        tokenizer.padding_side = "right"
        model = AutoModelForCausalLM.from_pretrained(model_str)
        model.half()
        model.to(rank)
        model.eval()
    ds1000 = DS1000Dataset(source_dir=args.source_dir, libs=args.libs, mode=args.mode)
    print("loaded dataset")
    inference(ds1000, args)
