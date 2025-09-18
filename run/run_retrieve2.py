# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import argparse
import os
import re
from bs4 import BeautifulSoup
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
from search import search
import tiktoken
from run_inference import gpt4_call#,CODE_GENERATION_EXAMPLE


# with open("ds1000_stackoverflow_id.json", "r") as f:
#     DS_1000_stackoverflow_id=json.load(f)
CODE_GENERATION_EXAMPLE=[
        {
            "role":"user",
            "content":"""
Here is an [example], you need to learn the format of completing the code from these examples:
Problem:
How can I delete the last row in a numpy array?

A:
<code>
import numpy as np

array = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

def f(a=array):
    # return the solution in this function    
    # result = f(a)                           
    ### BEGIN SOLUTION
[insert]
Please generate codes in [insert] block following the format rules, and should !!!not!!! generate the code before the [insert] block."""
        },
        {
            "role":"assistant",
            "content":"""
```python
    # Here is the code in the [insert] block
    # Delete the last row
    result = np.delete(a, -1, 0)
    return result
### END SOLUTION```"""
        },
        {
            "role":"user",
            "content":"""
Here is an [example], you need to learn the format of completing the code from these examples.
Problem:
How can I delete the last row in a numpy array?

A:
<code>
import numpy as np

array = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

</code>
result = ... # put solution in this variable
BEGIN SOLUTION
<code>

[insert]
Please generate codes in [insert] block following the format rules, and should !!!not!!! generate the code before the [insert] block."""
        },
        {
            "role":"assistant",
            "content":"""
```python
# Here is the correct code in the [insert] block
# Delete the last row
result = np.delete(a, -1, 0)
### END SOLUTION```"""}]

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


def gpt4_inference(output_dir: Path, prefix: str, system,suffix: str,args):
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
            args=args
        )

        # storing responses
        for batch_i in range(min(args.num_samples - batch_start, args.batch_size)):
            with open(
                    output_dir / f"{batch_start + batch_i}.py", "w", encoding="UTF-8"
            ) as f:
                if not args.basemodel_source == "azure":
                    f.write(response["choices"][batch_i]["text"] if "choices" in response else "")
                else:
                    f.write(response["choices"][batch_i]["message"]["content"] if "choices" in response else "")

            result = dict()
            if not args.basemodel_source == "azure":
                result["trg_prediction"] = response["choices"][batch_i]["text"] if "choices" in response else ""
                result["logprobs"] = response["choices"][batch_i]["logprobs"][
                    "token_logprobs"
                ] if "choices" in response else []
                result["tokens"] = response["choices"][batch_i]["logprobs"]["tokens"] if "choices" in response else []
            else:
                result["trg_prediction"] = response["choices"][batch_i]["message"]["content"] if "choices" in response else ""
            result["prompt"] = prefix

            with open(output_dir / f"{batch_start + batch_i}.json", "w") as f:
                json.dump(result, f)

import html2text as ht
text_maker = ht.HTML2Text()
text_maker.bypass_tables = False
text_maker.ignore_links = True
ENCODING = tiktoken.encoding_for_model("gpt-4")
def get_retrieve_prompt(query,search_results,content_path,stackoverflow_id_filter=None,max_length=10000):
    """
    get retrieve prompt
    """
    if not os.path.exists(content_path):
        return None
    with open(content_path,'r') as f:
        content=json.load(f)
    content_prompt=None
    if "type" in content and content["type"]=="stackoverflow":
        if str(content["question"]["items"][0]["question_id"])==str(stackoverflow_id_filter):
            print("Filter stackoverflow_id_filter -----------------------------------------------------------")
            return None
        content_prompt = "\n".join([
            f"StackOverflow title: {content['question']['items'][0]['title']}",
            f"StackOverflow question score: {content['question']['items'][0]['score']}",
            f"StackOverflow answer count: {content['question']['items'][0]['answer_count']}",
            f"StackOverflow question:",
            text_maker.handle(str(content['question']['items'][0]['body'])), # There are strange strings in body_markdown
            f"StackOverflow top answers:",
            "\n\n".join([f"StackOverflow Answer with {answer['score']} score (is_accepted: {answer['is_accepted']}):"+"\n"+text_maker.handle(str(answer['body'])) for answer in content['answers']['items'][:3]]),
            ])
    else:
        soup = BeautifulSoup(content["html"], 'html.parser')
        # 定位正文信息，这里使用CSS选择器，找到id为article的div标签
        article = soup.select_one('article') # TODO: what about more than 1 article?
        if article==None:
            article = soup.select_one('section') # https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html
            if article==None:
                # article= soup.find('div', class_='body', role='main')
                article= soup.find('div', class_='body') # https://matplotlib.org/3.4.3/gallery/ticks_and_spines/major_minor_demo.html
                if article==None:
                    article = soup.find('div', id='main') # https://www.w3schools.com/python/ref_string_isalpha.asp
                    if article==None:
                        return None
        
        content_prompt = text_maker.handle(str(article))
        # content_prompt = article.get_text()
    prompt = "\n".join([
        f"For the query [{query}], there are the background information from the website [{search_results['url']}]:",
        content_prompt,
    ])
    if len(ENCODING.encode(prompt))>max_length: # don't use too long prompt
        # TODO: how to find the useful section in https://pandas.pydata.org/docs/user_guide/indexing.html 
        # print(query, search_results['url'])
        prompt=None
    return prompt

def model_inference(output_dir: Path, prefix: str, system=None, suffix: str = None,args=None):
    """
    provide an interface for different models to use this inference framework
    """
    global model, tokenizer
    os.makedirs(output_dir, exist_ok=True)
    if "gpt" in args.model:
        # queries=get_query(output_dir,prefix)
        # online_search(output_dir,queries)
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
    prompts = []
    for lib in ds1000.libs:
        for problem_id in trange(len(ds1000[lib])):
            output_path=(args.output_dir
                / args.model
                / lib
                / args.mode
                / ("q" + str(problem_id)))
            os.makedirs(output_path, exist_ok=True)
            retrieve_path=(Path(args.retrieve_dir)
                / args.model
                / lib
                / args.mode
                / ("q" + str(problem_id)))
            # if (not args.overwrite_output_dir) and os.path.exists(output_paht/"online_search_results.json") and os.path.exists(output_paht/"query.json"):
            #     continue
            with open(retrieve_path/"query.json", "r") as f:
                queries=json.load(f)
            with open(retrieve_path/"plan.json", "r") as f:
                plan=f.read()
            with open(retrieve_path/"online_search_results.json", "r") as f:
                search_results=json.load(f)
            
            # # Load the first website content
            # file_list=os.listdir(output_paht)
            # w_id_min=100
            # contents=[]
            # for q_id,query in enumerate(queries):
            #     for file in file_list:
            #         if file.startswith(f'query{q_id}_website') and file.endswith('.json'):
            #             w_id = int(file[-5])
            #             if w_id<w_id_min:
            #                 w_id_min=w_id
            #     if w_id_min==100:
            #         contents.append(None)
            #     else:
            #         with open(output_paht/f'query{q_id}_website{w_id_min}.json', "r") as f:
            #             contents.append(json.load(f))
            #         search_results[query]=search_results[query][w_id_min]
            retrieve_prompt=[]
            urls=[]
            for q_id,query in enumerate(queries):
                for w_id,website in enumerate(search_results[query]):
                    content_prompt=get_retrieve_prompt(query,search_results[query][w_id],retrieve_path/f'query{q_id}_website{w_id}.json')#,DS_1000_stackoverflow_id[lib][problem_id])
                    if content_prompt!=None:
                        if search_results[query][w_id]["url"] not in urls: # If the same url for different query, only use the first one
                            urls.append(search_results[query][w_id]["url"])
                            retrieve_prompt.append(content_prompt)
                        break
            
            system="""
You need to help me write code based on the PROBLEM as follows. Previously had a round of conversation about this problem, you made a PLAN of it and came up with a QUERY that needs to be searched. I've searched for the background information you might need. You can selectively refer to it when writing your code.

There are some rules that you must follow for writing the codes:
+ You only need to output codes that can complete the code snippet. You do not need to output the codes before the [insert] block.
+ Return the codes directly, if you want to add some explanation, please add them to the comments. 
+ The execution result of the code must meet the requirements, including result formatting, etc. If the result is a table, it is also necessary to note that the header must be the same as the requirements, and the format of the table values must meet the requirements.
+ Background knowledge is for reference only and not all of the information you need to use in your code., please focus on code completion.

"""
            prefix = "\n\n".join([
                "PROBLEM:",
                ds1000[lib][problem_id]["prompt"],
                "[insert]\n",
                "---------------------",
                "Here's the plan you made earlier and the query to search for:  ",
                plan,
                "---------------------",
                "I've searched for the background information you might need. You can selectively refer to it when writing your code, noting that not all of the information you need to use in your code. The following information is the markdown text of the main information on the corresponding website.",
                "\n\n".join(retrieve_prompt),
                "---------------------",
                "Again, the PROBLEM is as follows:",
                ds1000[lib][problem_id]["prompt"],
                "[insert]\n",
                "Please generate codes in [insert] block following the format rules, and should !!!not!!! generate the code before the [insert] block."
                ])
            
            if args.basemodel_source != "export":
                model_inference(
                    output_path,
                    prefix,
                    system,
                    "",
                    args
                )
            else:
                prompts.append({"system": system, "example":CODE_GENERATION_EXAMPLE,"prompt":prefix}) # TODO:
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
        default="gpt4_retrieve_outputs_1208_2",
        help="Path to which the Codex responses will be cached at",
    )
    parser.add_argument(
        "--retrieve_dir",
        type=str,
        default="gpt4_retrieve_outputs_1205_old",
        help="Path to retrieve results",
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
