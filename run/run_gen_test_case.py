# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import argparse
import glob
import os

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
from run_test import test_helper

from run_retrieve2 import get_retrieve_prompt
from run_inference import gpt4_call

CODE_GENERATION_EXAMPLE=[
        {
            "role":"user",
            "content":"""
Here is an example, you need to learn the format of completing the code from these examples.
Problem:
How can I concatenate two lists into an array and delete the last row?

A:
<code>
import numpy as np

a = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
a.append([10, 11, 12])

</code>
result = ... # put solution in this variable
BEGIN SOLUTION
<code>"""
        },
        {
            "role":"assistant",
            "content":"""
Test case1:
```python
a = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
a.append([10, 11, 12])
```

Test case2:
```python
a = [[2, 4, 7], [3, 7, 3], [4, 6, 8]]
a.append([5, 3, 4])
```

Test case3:
```python
a = [[5, 5, 4], [2, 6, 7], [4, 2, 4]]
a.append([1, 3, 2])
```
"""
        },
        {
            "role":"user",
            "content":"""
Here is an example, you need to learn the format of completing the code from these examples.
Problem:
How can I delete the last row in a numpy array?

A:
<code>
import numpy as np

example_a = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

def f(a=example_a):
    # return the solution in this function    
    # result = f(a)                           
    ### BEGIN SOLUTION"""
        },
        {
            "role":"assistant",
            "content":"""
Test case1:
```python
a = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
```

Test case2:
```python
a = np.array([[2, 4, 7], [3, 7, 3], [4, 6, 8]])
```

Test case3:
```python
a = np.array([[5, 5, 4], [2, 6, 7], [4, 2, 4]])
```
"""
        }
    ]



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


llm_client = LLMClient()

def gpt4_inference(output_dir: Path, prefix: str,system, suffix: str,args=None):
    """
    Calls OpenAI API to get Codex responses and save prediction text and logprobs
    """
    # if outputs are already cached, we skip this sample
    for batch_start in range(0, args.num_samples, args.batch_size):
        all_cached = True
        for batch_i in range(min(args.num_samples - batch_start, args.batch_size)):
            if not all(
                    [
                        not args.overwrite_output_dir,
                        (output_dir / f"{batch_start + batch_i}.py").is_file(),
                        (output_dir / f"{batch_start + batch_i}.json").is_file(),
                    ]
            ):
                all_cached = False
        if all_cached:
            continue

        response = gpt4_call(
            prefix,
            system,
            CODE_GENERATION_EXAMPLE,
            suffix if args.mode == "Insertion" else None,
            batch_size=min(args.num_samples - batch_start, args.batch_size),
            args=args,
        )
            

        # storing responses
        for batch_i in range(min(args.num_samples - batch_start, args.batch_size)):
            result = dict()
            if not args.is_azure:
                result["trg_prediction"] = response["choices"][batch_i]["text"] if "choices" in response else ""
                result["logprobs"] = response["choices"][batch_i]["logprobs"][
                    "token_logprobs"
                ] if "choices" in response else []
                result["tokens"] = response["choices"][batch_i]["logprobs"]["tokens"] if "choices" in response else []
            else:
                result["trg_prediction"] = response["choices"][batch_i]["message"]["content"] if "choices" in response else ""
            result["prompt"] = prefix

            with open(output_dir / f"test_case.json", "w") as f:
                json.dump(result, f)


def model_inference(output_dir: Path, prefix: str,system, suffix: str = None,args=None):
    """
    provide an interface for different models to use this inference framework
    """
    global model, tokenizer
    os.makedirs(output_dir, exist_ok=True)
    if "gpt" in args.model:
        gpt4_inference(output_dir, prefix, system,suffix,args)
    else:
        # put your model's interface here
        pass


def inference(ds1000: DS1000Dataset, args):
    """
    A function for model inference

    Input:
    `ds1000` is a `DS1000Dataset` object
    """
    for lib in ds1000.libs:
        for problem_id in trange(len(ds1000[lib])):
            if os.path.exists(Path(args.output_dir) / args.model / lib / args.mode / ("q" + str(problem_id)) / "test_case.json"):
                continue   
            generated_code_path = (
                    Path(args.output_dir) / args.model / lib / args.mode / ("q" + str(problem_id))
            )
            os.makedirs(Path(args.output_dir) / args.model /lib/args.mode /("q" + str(problem_id)), exist_ok=True)

            system="""
I will give you a description of a PROBLEM which needs to be solved by generating code. I need test case (input for code) for testing if the generated code is correct. Generate up to 3 test cases for me.

There are some rules that you need to follow:
+ If there is not input for the code, you should not generate test case and should not return any ```python.
+ If the input is fixed or it's not appropriate to have several different inputs, you can just generate one test case.
+ If the input has more than one variable, then the test case needs to contain all the variables.
+ Please keep the variable names the same as in the question.
+ If the input variable is a example for a function, you should retain variable names without "example".
+ You should return all variables or functions before "BEGIN SOLUTION", and make sure the variables or functions can directly be executed. E.g., you should not return the definition of load_data() function without using it, you should not load csv from local file, etc. 

"""
            prefix="\n".join(["PROBLEM:",
                              ds1000[lib][problem_id]["prompt"]])
            model_inference(
                Path(args.output_dir)
                / args.model
                / lib
                / args.mode
                / ("q" + str(problem_id)),
                prefix,
                system,
                "",
                args,
            )


if __name__ == "__main__":
    check_version()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="gpt4",
        choices=["codex-cushman", "codex001", "codex002", "incoder-1B", "gpt4","gpt-35-turbo-16k-0613","gpt-4-turbo","gpt-4-32k-0613"],
        help="Type of Codex Model to run",
    )
    parser.add_argument(
        "--is_azure",
        action="store_true",
        default=False,
        help="Is model in azure?",
    )
    parser.add_argument(
        "--mode", type=str, default="Completion", choices=["Insertion", "Completion"]
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="gpt4_ppo_outputs",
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
        default=20,
        help="Number of requests to issue at one time",
    )
    parser.add_argument(
        "--libs",
        type=str,
        nargs="+",
        default="all",
        help="Specify the subset of DS-1000 to run on. e.g., specifying `--libs Numpy Pandas` will only inference on the Numpy and Pandas split of DS-1000",
    )
    parser.add_argument(
        "--refine_error",
        type=bool,
        default=True,
        help="Whether to refine the error code",
    )
    parser.add_argument(
        "--refine_exec",
        type=bool,
        default=True,
        help="Whether to refine the executed code",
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
