"""时间序列预测工作流。入口见 ForecastWorkflow.run，数据和任务设置见 __init__。
沿用原工程目录、模型、工具接口及各分支的日志格式。
"""


import re
import gc
import json
import csv
import time
import torch
import textwrap
import pandas as pd
import numpy as np

from string import Template
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.fft import fft
from sklearn.linear_model import LinearRegression

from functions import function_factory
from tool_sets import generate_tools_tags, TOOLS
from AutoGluon_ensemble import run_ag_ensemble


LOG_DIR = "/root/autodl-tmp/Zihang/llm_function_calling/revise_1_results/logs"
HR_LOG_DIR = "/root/autodl-tmp/Zihang/llm_function_calling/revise_2_results/logs"


def clear_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()

def get_gpu_memory_stats():
    """
    获取当前 GPU 显存信息（单位 MB）
    """
    if not torch.cuda.is_available():
        return {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "max_allocated_mb": 0.0,
            "max_reserved_mb": 0.0,
        }

    torch.cuda.synchronize()
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 2),
        "reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 2),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "max_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
    }

def reset_gpu_peak_stats():
    """
    在某个模块开始前重置 peak 显存统计
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

def record_module_gpu_stats(timestamps, module_name, when):
    """
    记录某个模块某个时间点的 GPU 占用
    when: 'start' 或 'end'
    """
    stats = get_gpu_memory_stats()
    timestamps[f"{module_name}_{when}_gpu_allocated_mb"] = stats["allocated_mb"]
    timestamps[f"{module_name}_{when}_gpu_reserved_mb"] = stats["reserved_mb"]
    timestamps[f"{module_name}_{when}_gpu_max_allocated_mb"] = stats["max_allocated_mb"]
    timestamps[f"{module_name}_{when}_gpu_max_reserved_mb"] = stats["max_reserved_mb"]

def fill_module_gpu_defaults(timestamps, module_name):
    keys = [
        f"{module_name}_start_gpu_allocated_mb",
        f"{module_name}_start_gpu_reserved_mb",
        f"{module_name}_start_gpu_max_allocated_mb",
        f"{module_name}_start_gpu_max_reserved_mb",
        f"{module_name}_end_gpu_allocated_mb",
        f"{module_name}_end_gpu_reserved_mb",
        f"{module_name}_end_gpu_max_allocated_mb",
        f"{module_name}_end_gpu_max_reserved_mb",
    ]
    for k in keys:
        if k not in timestamps:
            timestamps[k] = ""


def _start_stage(timestamps, name):
    timestamps[f"{name}_start"] = time.time()
    reset_gpu_peak_stats()
    record_module_gpu_stats(timestamps, name, "start")

def _end_stage(timestamps, name):
    end = time.time()
    if name != "ensemble":
        timestamps[f"{name}_end"] = end
    timestamps[f"{name}_duration_sec"] = end - timestamps[f"{name}_start"]
    record_module_gpu_stats(timestamps, name, "end")

def _write_log(filename, content, directory=LOG_DIR):
    with open(f"{directory}/{filename}", "w", encoding="utf-8") as f:
        f.write(content)

def _refinement_step(agent, tool_call, history, responses, log_dir):
    """执行一次调参请求。即使本轮停止，也保留最后一次总结对话。"""
    reply = agent.call_function(tool_call) if tool_call is not None else None
    keep_going = reply is not None
    if keep_going:
        responses["train_tool_call"].append(tool_call)
        responses["train_results"].append(reply)
    else:
        reply = "Done. Do an overall summary."

    response, history = agent.chat(query=reply, history=history)
    print(response)
    responses["final"] = response
    _write_log("HR_agent_output.txt", response, log_dir)
    return keep_going, history, response, reply


class Agent:
    """
    修正版 Agent：
    1. 不使用可变默认参数
    2. _chat 不修改外部 history
    3. 由外层统一维护 history
    """

    def __init__(self, system_prompt: str, model_name: str):
        self.system_prompt = system_prompt
        self.model_name = model_name
        self.model = None
        self.tokenizer = None

    def load(self):
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

    def unload(self):
        if self.model is not None:
            del self.model
        if self.tokenizer is not None:
            del self.tokenizer
        self.model = None
        self.tokenizer = None
        clear_gpu_memory()

    def _ensure_loaded(self):
        if self.model is None or self.tokenizer is None:
            raise Exception("model or tokenizer is not loaded. Use agent.load() before chat.")

    def _build_messages(self, query, system_prompt=None, history=None):
        """
        根据 system prompt 和 history 构造消息。
        不修改传入的 history。
        """
        if history is None:
            history = []

        prompt = system_prompt if system_prompt is not None else self.system_prompt

        if len(history) > 0:
            messages = [dict(m) for m in history]
            messages.append({"role": "user", "content": query})
        else:
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": query}
            ]
        return messages, prompt

    def _generate(self, messages, max_new_tokens=512):
        self._ensure_loaded()

        print("===== INPUT MESSAGES =====")
        print(messages)

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        model_inputs = self.tokenizer(
            [text],
            return_tensors="pt"
        ).to(self.model.device)

        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens
        )

        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        responses = self.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )
        return responses

    def _chat(self, query, system_prompt=None, history=None, max_new_tokens=512):
        """
        仅负责推理，不改 history
        """
        messages, used_system_prompt = self._build_messages(
            query=query,
            system_prompt=system_prompt,
            history=history
        )
        responses = self._generate(messages, max_new_tokens=max_new_tokens)
        return responses, used_system_prompt

    def chat(self, query, system_prompt=None, history=None, max_new_tokens=512):
        """
        普通对话。由这里统一维护 history。
        """
        if history is None:
            history = []

        responses, used_system_prompt = self._chat(
            query=query,
            system_prompt=system_prompt,
            history=history,
            max_new_tokens=max_new_tokens
        )
        response = responses[0]

        if len(history) == 0:
            history.append({"role": "system", "content": used_system_prompt})
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": response})

        return response, history

    def chat_with_file(self, query, file_contents=None, tools=None, history=None, max_new_tokens=512):
        """
        带文件上下文的对话，可选工具。
        """
        if history is None:
            history = []
        if file_contents is None:
            file_contents = []
        if tools is None:
            tools = []

        self._ensure_loaded()

        if len(history) > 0:
            used_system_prompt = history[0]["content"]
        else:
            if len(tools) > 0:
                used_system_prompt = Template(
                    textwrap.dedent("""\
                        You are Qwen, created by Alibaba Cloud. You are a helpful assistant.
                        Current Date: 2024-09-30

                        # Tools

                        You may call one or more functions to assist with the user query.

                        You are provided with function signatures within <tools></tools> XML tags:

                        $tools

                        For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
                        <tool_call>
                        {"name": <function-name>, "arguments": <args-json-object>}
                        </tool_call>
                    """)
                ).substitute(tools=tools)
            else:
                used_system_prompt = self.system_prompt

        if len(file_contents) > 0:
            if isinstance(file_contents, list):
                context = "\n\n".join([str(x) for x in file_contents])
            else:
                context = str(file_contents)

            if len(context) > 8192:
                context = context[:8192]

            final_query = f"Answer the question with the context:\n{context}\n\nQuestion: {query}"
        else:
            final_query = query

        responses, _ = self._chat(
            query=final_query,
            system_prompt=used_system_prompt,
            history=history,
            max_new_tokens=max_new_tokens
        )

        if len(history) == 0:
            history.append({"role": "system", "content": used_system_prompt})
        history.append({"role": "user", "content": final_query})

        response = None
        if len(tools) > 0:
            for r in responses:
                rr = str(r).strip().replace("\n", "")
                if rr.startswith("<tool_call>") and rr.endswith("</tool_call>"):
                    response = r
                    break

            if response is None:
                fallback = self._generate(
                    [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": final_query}
                    ],
                    max_new_tokens=max_new_tokens
                )[0]
                response = "No function found to execute. Below is the answer without using any tool:\n" + fallback
        else:
            response = responses[0]

        history.append({"role": "assistant", "content": response})
        return response, history

    def chat_with_tools(self, query, tools=None, history=None, max_new_tokens=512):
        """
        纯工具调用模式。
        """
        if history is None:
            history = []
        if tools is None:
            tools = []

        self._ensure_loaded()

        if len(history) > 0:
            used_system_prompt = history[0]["content"]
        else:
            used_system_prompt = Template(
                textwrap.dedent("""\
                    You are Qwen, created by Alibaba Cloud. You are a helpful assistant.
                    Current Date: 2024-09-30

                    # Tools

                    You may call one or more functions to assist with the user query.

                    You are provided with function signatures within <tools></tools> XML tags:

                    $tools

                    For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
                    <tool_call>
                    {"name": <function-name>, "arguments": <args-json-object>}
                    </tool_call>
                """)
            ).substitute(tools=tools)

        responses, _ = self._chat(
            query=query,
            system_prompt=used_system_prompt,
            history=history,
            max_new_tokens=max_new_tokens
        )

        if len(history) == 0:
            history.append({"role": "system", "content": used_system_prompt})
        history.append({"role": "user", "content": query})

        response = None
        for r in responses:
            rr = str(r).strip().replace("\n", "")
            if rr.startswith("<tool_call>") and rr.endswith("</tool_call>"):
                response = r
                break

        if response is None:
            fallback = self._generate(
                [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": query}
                ],
                max_new_tokens=max_new_tokens
            )[0]
            response = "No function found to execute. Below is the answer without using any tool:\n" + fallback

        history.append({"role": "assistant", "content": response})
        return response, history

    def call_function(self, func_call_query):
        """
        支持解析：
        <tool_call>
        {"name": "...", "arguments": {...}}
        </tool_call>
        """
        matches = re.findall(r"<tool_call>(.*?)</tool_call>", func_call_query, re.DOTALL)
        if len(matches) == 0:
            return None

        result_json = ""
        for m in matches:
            call_json_str = m.strip()

            parsed = None
            try:
                parsed = json.loads(call_json_str)
            except Exception:
                try:
                    repaired = call_json_str.replace("\n", " ").replace("'", '"')
                    parsed = json.loads(repaired)
                except Exception as e:
                    raise ValueError(f"Failed to parse tool call JSON:\n{call_json_str}\nError: {e}")

            if "name" not in parsed or "arguments" not in parsed:
                raise ValueError(f"Invalid tool call format: {parsed}")

            func_name = parsed["name"]
            arguments = parsed["arguments"]

            if func_name not in function_factory:
                raise KeyError(f"Function `{func_name}` not found in function_factory.")

            func = function_factory[func_name]
            func(**arguments)
            result = func.to_json()
            result_json += f"<tool_response>\n{result}\n</tool_response>\n"

        return result_json

    def call_function_oringin_return(self, func_call_query):
        """
        支持解析：
        <tool_call>
        {"name": "...", "arguments": {...}}
        </tool_call>

        返回：
        - 单个工具调用：直接返回该函数的原始 return
        - 多个工具调用：返回所有函数 return 组成的 list
        - 没有匹配到 tool_call：返回 None
        """
        matches = re.findall(r"<tool_call>(.*?)</tool_call>", func_call_query, re.DOTALL)
        if len(matches) == 0:
            self.last_raw_tool_result = None
            return None

        raw_results = []
        called_tools = []

        for m in matches:
            call_json_str = m.strip()

            parsed = None
            try:
                parsed = json.loads(call_json_str)
            except Exception:
                try:
                    repaired = call_json_str.replace("\n", " ").replace("'", '"')
                    parsed = json.loads(repaired)
                except Exception as e:
                    raise ValueError(f"Failed to parse tool call JSON:\n{call_json_str}\nError: {e}")

            if "name" not in parsed or "arguments" not in parsed:
                raise ValueError(f"Invalid tool call format: {parsed}")

            func_name = parsed["name"]
            arguments = parsed["arguments"]

            if func_name not in function_factory:
                raise KeyError(f"Function `{func_name}` not found in function_factory.")

            func = function_factory[func_name]

            # 直接拿原始 return
            returned = func(**arguments)

            raw_results.append(returned)
            called_tools.append({
                "name": func_name,
                "arguments": arguments
            })

        self.last_called_tools = called_tools
        self.last_raw_tool_result = raw_results[0] if len(raw_results) == 1 else raw_results

        return self.last_raw_tool_result

    def chat_with_history(self, query, history=None, max_new_tokens=512):
        """
        保留接口，但内部调用 chat。
        """
        return self.chat(query=query, history=history, max_new_tokens=max_new_tokens)

def safe_extract_json_block(text: str):
    """
    从模型输出中尽量提取第一个 JSON 对象
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Cannot find valid JSON object in:\n{text}")
    return json.loads(text[start:end + 1])


def call_AutoML_agent(
    agent,
    train_params,
    timestamps,
    responses,
    NB_history,
    train_history,
    finetune_history,
    TOOLS,
    need_train=True,
    fe_agent=None,
    log_dir="/root/autodl-tmp/Zihang/llm_function_calling/revise_1_results/logs"
):
    """
    Run AutoML agent workflow:
    1. Train NBeats with initial AutoML settings
    2. Optionally enter hyperparameter refinement loop
    3. Record timestamps, GPU stats, logs, and responses

    Returns:
        dict containing updated histories, timestamps, and responses
    """

    # === Step 1: Initial AutoML training ===
    agent.unload()
    agent.load()

    _start_stage(timestamps, "NB")

    query_NB = (
        f"The dataset is very special and requires using the AutoML tools."
        f"Currently the only choice is 'train_NBeats'"
        f"The input data is /root/autodl-tmp/Zihang/llm_function_calling/data/preprocessing_results.pt. "
        f"The input size is {train_params['input_size']} and the output size is {train_params['output_size']}. "
        f"The following parameters should be set as: "
        f"'stacks': 2, 'layers': 2, 'layer_size': 2, "
        f"'min_val_loss': 20, 'batch_size': 16. "
        f"Patience should be set larger than 60. Set epoches to be 60. "
        f"The scenario is {train_params['scenario']}. "
        f"Use NBeats."
        "No additional text is allowed."
    )

    tool_call, NB_history = agent.chat_with_file(
        query=query_NB,
        file_contents=[],
        tools=[generate_tools_tags(TOOLS["AutoML_train"])],
        history=NB_history
    )

    print("Train history:", NB_history)

    tool_call_response = None
    if tool_call is not None:
        tool_call_response = agent.call_function(tool_call)
        print("Train tool response:", tool_call_response)

    _write_log("NB_AutoML_output1.txt", str(tool_call), log_dir)

    if tool_call_response is not None:
        response, train_history = agent.chat(
            query=tool_call_response,
            history=train_history
        )
        print(response)

        _write_log("NB_AutoML_output2.txt", response, log_dir)

        responses["train_tool_call"].append(tool_call)
        responses["train_results"].append(response)

    _end_stage(timestamps, "NB")

    # === Step 2: Hyperparameter refinement loop ===
    if need_train and len(responses["train_tool_call"]) > 0 and len(responses["train_results"]) > 0:
        if fe_agent is not None:
            fe_agent.unload()
            agent.load()
        finetune_history = _refine_automl(agent, timestamps, responses, finetune_history, TOOLS, log_dir)

    return {
        "timestamps": timestamps,
        "responses": responses,
        "NB_history": NB_history,
        "train_history": train_history,
        "finetune_history": finetune_history,
    }


def _refine_automl(agent, timestamps, responses, finetune_history, TOOLS, log_dir):
    flag = True

    while flag:
        if "HR_start" not in timestamps:
            _start_stage(timestamps, "HR")

        tool_call, finetune_history = agent.chat_with_file(
            query=(
                "Analyze the tool call and its results in the context given. "
                "If the results is not good enough, then finetune the hyper parameters and use tools train the model again. "
                "Do not consider min_val_loss, just consider convergence trend. "
                "Else, just say good enough."
            ),
            file_contents=[
                str(responses["train_tool_call"][-1]),
                str(responses["train_results"][-1])
            ],
            tools=[generate_tools_tags(TOOLS["nn_train"])],
            history=finetune_history
        )

        print("Finetune history:", finetune_history)
        flag, finetune_history, _, _ = _refinement_step(
            agent, tool_call, finetune_history, responses, log_dir
        )
        _end_stage(timestamps, "HR")
    return finetune_history


class ForecastWorkflow:
    """一次运行共享一组模型、对话历史、工具结果和计时记录。"""

    def run(self):
        self._plan()
        self._analyze_time_series()
        self._select_steps()

        if self.df.shape[1] != 1:
            self._run_multiple_columns()
        elif self.need_train:
            self._run_single_column()

        self._ensemble()
        self._save_results()

    def __init__(self):
        self.timestamps = {}
        self.program_start = time.time()
        self.timestamps["program_start"] = self.program_start

        self.data_path = "./data/PV_data.csv"
        # self.data_path = "./data/PV_data_0.csv"
        # self.data_path = "./data/SIM_load.csv"
        # self.data_path = "./data/SIM_LoadWithPv.csv"
        # self.data_path = "./data/SIM_wind_turbin.csv"
        # self.data_path = "./data/SIM_FCAS_2023.csv"
        # self.data_path = "./data/SIM_imbalance_electricity_price.csv"
        # self.data_path = "./data/SIM_ECL.csv"
        # self.data_path = "./data/SIM_ETTh1.csv"
        # self.data_path = "./data/SIM_traffic.csv"
        # self.data_path = "./data/SIM_weather.csv"
        # self.data_path = "./data/SIM_supermarket_load.csv"
        # self.data_path = "./data/SIM_Plant_Generation.csv"
        # self.data_path = "./data/SIM_ECL_S0.csv"

        self.responses = {
            "train_results": [],
            "train_tool_call": []
        }

        self.agent = Agent(
            system_prompt=textwrap.dedent("You are a helpful assistant."),
            model_name="/root/autodl-tmp/Qwen/Qwen2.5-7B-Instruct"
        )
        self.HR_agent = Agent(
            system_prompt=textwrap.dedent("You are a helpful assistant."),
            model_name="/root/autodl-tmp/Zihang/llm_function_calling/HR_SFT/finetuned_LLM/checkpoint-600"
        )
        self.agent.load()

        self.time_agent = None
        self.fe_agent = None
        self.information_TP = None

        with open("./data/model_summaries.txt", "r", encoding="utf-8") as f:
            self.model_context = f.read()
        self.fe_context = self._prepare_header()

        previous_memory_prompt = "Now we start a new mission. Ignore all previous task settings."

        self.user_prompt = (
            previous_memory_prompt
            # + "Now I am working on a time series public wind turbine generated power forecast task, "
            # + "Now I am working on a time series conventional electricity consuming load (ECL) power forecast task, "
            + "Now I am working on a time series private PV power forecast task, "
            + "Input size is 16 and the output size is 1. "
            + "I will provide you with a feature dataset. "
            # + "Please choose a most appropriate model to get high accuracy as you think. "
            + "Please use iTransformer as the NN to train the datas. iTransformer is"
            + "remember as the NN in the functions to train. "
            # + "Please do feature engineering before training. "
            + "Do not need feature engineering, do not mention feature in your answer. "
            + "Train it. provide the results."
        )

        # 每个阶段独立 history，避免串轮次
        self.leader_history = []
        self.jd_history = []
        self.tp_history = []
        self.fe_history = []
        self.preprocess_history = []
        self.preprocess_multicolumn_history = []
        self.NB_history = []
        self.train_history = []
        self.finetune_history = []
        self.ensemble_history = []
        self.HR_history = []

    def _prepare_header(self, rename_target=False):
        self.df = pd.read_csv(self.data_path)
        if rename_target:
            self.df = self.df.rename(columns={self.df.columns[0]: "target"})
        self.df.to_csv("./data/fe_data.csv", index=False)
        with open("./data/fe_data.csv", "r", encoding="utf-8") as f:
            return f.readline().strip()

    def _plan(self):
        _start_stage(self.timestamps, "leader")

        self.response, self.leader_history = self.agent.chat(
            query=self.user_prompt
                  + " Describe each step in less than 5 words with no additional text."
                  + " Remember input size and output size and each step in less than 5 words."
                  + " If feature engineering is required, consider 'feature engineering' as the name in one of the steps.",
            history=self.leader_history
        )
        self.responses["structural_output"] = self.response
        print(self.response)

        self.steps = [x.strip() for x in self.response.split(".") if x.strip()]
        print(self.steps)

        _write_log("leader_agent_output1.txt", self.response)

        self.response, self.leader_history = self.agent.chat(
            query=(
                "What is the input size and output size and the scenario? "
                "Please output in valid JSON format. "
                "Example:\n"
                '{"input_size": a, "output_size": b, "scenario": c}\n'
                "If NN is assigned, also remember NN. "
                "Example:\n"
                '{"input_size": a, "output_size": b, "scenario": c, "NN_assigned": d}'
            ),
            history=self.leader_history
        )

        print(self.response)

        _write_log("leader_agent_output2.txt", self.response)

        _end_stage(self.timestamps, "leader")

        self.train_params = safe_extract_json_block(self.response)

    def _analyze_time_series(self):
        self.time_agent = Agent(
            system_prompt=textwrap.dedent("You are a helpful assistant."),
            model_name='/root/autodl-tmp/Qwen/Qwen2.5-7B-Instruct'
        )
        self.agent.unload()
        self.time_agent.load()
        file_contents = self._prepare_header()
        _start_stage(self.timestamps, "TP")

        ## target autocorrelation
        tool_call_tp1, self.tp_history = self.time_agent.chat_with_file(
            query=(
                "The context is from file at path `./data/fe_data.csv` and calculate target autocorrelation for me. "
                "The following parameters should be set as: 'max_lag': 300, 'min_period_lag': 2. "
                "The tool name is 'target_autocorrelation'."
                "No additional text is allowed."
            ),
            file_contents=[file_contents],
            tools=[TOOLS["target_autocorrelation"]],
            history=self.tp_history
        )
        print("TP history:", self.tp_history)

        tool_result_tp1 = None
        if tool_call_tp1 is not None:
            # 这一步虽然返回 None，但会触发工具执行，并把结果存到 function_factory[tool_name].result
            _ = self.time_agent.call_function_oringin_return(tool_call_tp1)
            # 不从 call_function_oringin_return 的返回值取，而是直接从工具对象里取
            tool_result_tp1 = function_factory["target_autocorrelation"].result
        self.responses["TP1"] = tool_result_tp1
        print("TP1:", self.responses["TP1"])

        _write_log("time_agent_output_1.txt", str(tool_call_tp1))

        _write_log("time_agent_orin_1.txt", str(self.responses["TP1"]))
        _end_stage(self.timestamps, "TP")
        self.information_TP = (
            "The time-series characteristics of the data are as follows: "
            + str(self.responses["TP1"])
            + " "
            + " Other information is as follows: "
        )

        self.time_agent.unload()
        self.agent.load  # 保留原脚本的属性访问，此处不调用 load()。

    def _select_steps(self):
        self.need_fe = any("feature" in r.lower() for r in self.steps)
        self.need_preprocess = any(x in r.lower() for x in ["split", "process"] for r in self.steps)
        self.need_train = any("train" in r.lower() for r in self.steps)

    def _run_multiple_columns(self):
        if self.need_fe:
            self._route_features()
        # 特殊分支完成后仍继续执行常规流程。
        if self.need_preprocess:
            self._preprocess_standard()
        if self.need_train:
            self._train_nn()
        self._refine_nn()

    def _run_single_column(self):
        self.df = pd.read_csv(self.data_path)
        self.df = self.df.rename(columns={self.df.columns[0]: "target"})
        self.df['data'] = self.df['target']
        self.df.to_csv("./data/fe_data.csv", index=False)
        if self.need_preprocess:
            self._preprocess_single()
        self._train_automl()

    def _route_features(self):
        need_fe_1 = self._judge_columns()
        if need_fe_1:
            self.agent.unload()
            if self.df.shape[1] != 2:
                self._engineer_features()
        elif (not need_fe_1 and self.need_preprocess) or (self.df.shape[1] == 2):
            self._preprocess_multi_object()
            if self.need_train:
                self._train_automl()

    def _judge_columns(self):
        file_contents = self._prepare_header(rename_target=True)
        _start_stage(self.timestamps, "FE")

        jd_answer, self.jd_history = self.agent.chat_with_file(
            query=(
                "The context is from file at path `./data/fe_data.csv`."
                "Determine whether the feature names are identical except for numbers and codes.."
                "If other column names are all the same except for numerical indices, "
                "and there are more than 10 of them, the features can be regarded as abstract and uninterpretable. "
                "In that case, feature engineering is fundamentally unnecessary, then please answer 'yes'."
                "If column names have discriminability, please answer 'no'."
                "For example, columns like 'Temperature' 'Visibility' 'DewPoint' 'energy', quite different, answer 'no'"
                "If column names quite similar, please answer 'yes'."
                "For example, columns like 'server_1' 'server_2' 'server_3' 'server_a' 'server_b' 'server_s', quite similar, answer 'yes'"
                "columns like 'ACC' 'PCC' 'PEM' 'APE' 'EMP', a bit different not just the number,answer 'no'"
                "'HUFL,HULL,MUFL,MULL,LUFL,LULL,OT' are all different from each other, answer 'no'"
                "remember to check the columns!!!"
                "Check the columns I provide you!!!"
                "Answer only one word: 'yes' or 'no'."
                "You are only allowed to answer 'yes' or 'no'."
            ),
            file_contents=[file_contents],
            tools=None,
            history=self.jd_history
        )
        _write_log("jd_agent_output1.txt", jd_answer)

        jd_result = [x.strip() for x in jd_answer.split(".") if x.strip()]
        print(f"jd_result = {jd_result}")
        need_fe_1 = any(("no" or "false") in r.lower() for r in jd_result)
        print(f"data_detector = {need_fe_1}")
        return need_fe_1

    def _engineer_features(self):
        self.fe_agent = Agent(
            system_prompt=textwrap.dedent("You are a helpful assistant."),
            model_name='/root/autodl-tmp/Zihang/llm_function_calling/outputs/qwen2.5_sft_lora'
        )
        self.fe_agent.load()
        file_contents = self._prepare_header()
        _start_stage(self.timestamps, "FE")

        self.tool_call, self.fe_history = self.fe_agent.chat_with_file(
            query=(
                "The context is from file at path `./data/fe_data.csv` and do the feature engineering for me. "
                "'divide_columns' tool is not allowed to be used. "
                "You should not use the first for feature engineering. "
                "The target column is the first column and target column should not be included in any feature engineering process. "
                "You need to analyze the column names, guess its meaning and relationship to the target column. "
                "Try to find the most helpful and related columns and do feature engineering. "
                "You can only use tools provided to process the file as you need. "
                "Do not use divide_columns, DONOT USE the tool of DIVIDE, as there might be feature value as 0, which cannot be divided."
                "No additional text is allowed."
            ),
            file_contents=[file_contents],
            tools=[TOOLS["feature_engineering"]],
            history=self.fe_history
        )

        print("FE history:", self.fe_history)

        self.tool_call_response = None
        if self.tool_call is not None:
            self.tool_call_response = self.fe_agent.call_function(self.tool_call)
            print("FE tool response:", self.tool_call_response)

        self.responses["auto_fe"] = self.tool_call

        _write_log("FE_agent_output.txt", str(self.tool_call))

        _end_stage(self.timestamps, "FE")

    def _apply_preprocessing(self):
        self.tool_result = None
        if self.tool_call is not None:
            self.tool_result = self.agent.call_function_oringin_return(self.tool_call)
            if self.tool_result is not None and isinstance(self.tool_result, dict):
                print("input_x_train.shape =", self.tool_result["input_x_train"].shape)
                print("label_y_train.shape =", self.tool_result["label_y_train"].shape)
                self.responses["preprocessing_data"] = self.tool_result
            self.responses["preprocessing"] = self.response

    def _preprocess_multi_object(self):
        if self.fe_agent is not None:
            self.fe_agent.unload()
            self.agent.load()
        _start_stage(self.timestamps, "DP")

        self.tool_call, self.preprocess_multicolumn_history = self.agent.chat_with_tools(
            query=(
                "Do data preprocessing use the tools in the context for the input data './data/fe_data.csv'. "
                f"The input size is {self.train_params['input_size']} and output size is {self.train_params['output_size']}. "
                "Train:Valid:Test=0.7:0.2:0.1."
                "This is a special situation, the data column are not features, you should use 'preprocess_MultiColumn' instead of 'preprocess'"
            ),
            tools=[generate_tools_tags(TOOLS["preprocessing_multi_objects"])],
            history=self.preprocess_multicolumn_history
        )
        print("Preprocess history:", self.preprocess_history)
        self._apply_preprocessing()
        if self.tool_call is not None:
            _write_log("DP_agent_output.txt", self.response)
        _end_stage(self.timestamps, "DP")

    def _preprocess_standard(self):
        if self.fe_agent is not None:
            self.fe_agent.unload()
            self.agent.load()
        if self.time_agent is not None:
            self.time_agent.unload()
            self.agent.load()
        if self.agent is None:
            self.agent.load()
        _start_stage(self.timestamps, "DP")

        self.tool_call, self.preprocess_history = self.agent.chat_with_tools(
            query=(
                "Do data preprocessing use the tools in the context for the input data './data/fe_data.csv'. "
                f"The input size is {self.train_params['input_size']} and output size is {self.train_params['output_size']}. "
                "Train:Valid:Test=0.7:0.2:0.1, "
                "This is a common preprocess, just use preprocess tool."
            ),
            tools=[generate_tools_tags(TOOLS["preprocessing"])],
            history=self.preprocess_history
        )
        print("Preprocess history:", self.preprocess_history)
        self._apply_preprocessing()
        _write_log("DP_agent_output.txt", self.response)
        _end_stage(self.timestamps, "DP")

    def _preprocess_single(self):
        if self.fe_agent is not None:
            self.fe_agent.unload()
            self.agent.load()
        if self.HR_agent is not None:
            self.HR_agent.unload()
            self.agent.load()
        _start_stage(self.timestamps, "DP")

        self.tool_call, self.preprocess_history = self.agent.chat_with_tools(
            query=(
                "Do data preprocessing use the tools in the context for the input data './data/fe_data.csv'. "
                f"The input size is {self.train_params['input_size']} and output size is {self.train_params['output_size']}. "
                "Train:Valid:Test=0.7:0.2:0.1"
            ),
            tools=[generate_tools_tags(TOOLS["preprocessing"])],
            history=self.preprocess_history
        )
        print("Preprocess history:", self.preprocess_history)
        self._apply_preprocessing()
        if self.tool_call is not None:
            _write_log("DP_agent_output.txt", self.response)
        _end_stage(self.timestamps, "DP")

    def _train_automl(self):
        self.result = call_AutoML_agent(
            agent=self.agent,
            train_params=self.train_params,
            timestamps=self.timestamps,
            responses=self.responses,
            NB_history=self.NB_history,
            train_history=self.train_history,
            finetune_history=self.finetune_history,
            TOOLS=TOOLS,
            need_train=self.need_train,
            fe_agent=self.fe_agent
        )

        self.timestamps = self.result["timestamps"]
        self.responses = self.result["responses"]
        self.NB_history = self.result["NB_history"]
        self.train_history = self.result["train_history"]
        self.finetune_history = self.result["finetune_history"]

    def _train_nn(self):
        if self.fe_agent is not None:
            self.fe_agent.unload()
            self.agent.load()

        _start_stage(self.timestamps, "NN")
        query_NN = self._nn_query()
        self.tool_call, self.train_history = self.agent.chat_with_file(
            query=query_NN,
            file_contents=[self.model_context],
            tools=[generate_tools_tags(TOOLS["nn_train"])],
            history=self.train_history
        )

        print("Train history:", self.train_history)

        self.tool_call_response = None
        if self.tool_call is not None:
            self.tool_call_response = self.agent.call_function(self.tool_call)
            print("Train tool response:", self.tool_call_response)

        _write_log("NN_agent_output1.txt", str(self.tool_call))

        if self.tool_call_response is not None:
            self.response, self.train_history = self.agent.chat(
                query=self.tool_call_response,
                history=self.train_history
            )
            print(self.response)

            _write_log("NN_agent_output2.txt", self.response)

            self.responses["train_tool_call"].append(self.tool_call)
            self.responses["train_results"].append(self.response)

        _end_stage(self.timestamps, "NN")

    def _nn_query(self):
        if 'NN_assigned' in self.train_params and self.train_params['NN_assigned']:
            query_NN = self.information_TP + (
                f"If NN is assigned, use {self.train_params['NN_assigned']}, for the input data /root/autodl-tmp/Zihang/llm_function_calling/data/preprocessing_results.pt. "
                f"The input size is {self.train_params['input_size']} and the output size is {self.train_params['output_size']}. "
                f"If the following parameters exist, their values should be: "
                f"'num_kernels': {self.train_params['output_size']}, 'e_layers': 2, 'top_k': 1, "
                f"'min_val_loss': 20, 'batch_size': 16. "
                f"Patience should be set larger than 60. Set epoches to be 10. "
                f"The scenario is {self.train_params['scenario']}. "
                f"Use {self.train_params['NN_assigned']}. "
                f"Again, pred_len: {self.train_params['output_size']}. "
                "Once model is determined, use the tools provided to train the model. "
                "No additional text is allowed."
            )
        else:
            query_NN = self.information_TP + (
                "Select the most proper model by the context given for the input data /root/autodl-tmp/Zihang/llm_function_calling/data/preprocessing_results.pt. "
                f"The input size is {self.train_params['input_size']} and the output size is {self.train_params['output_size']}. "
                f"If the following parameters exist, their values should be: "
                f"'num_kernels': {self.train_params['output_size']}, 'e_layers': 2, 'top_k': 1, 'n_heads'<'d_model'"
                f"'min_val_loss': 20, 'batch_size': 16. "
                f"Patience should be set larger than 60. Set epoches to be 10. "
                f"The scenario is {self.train_params['scenario']}. "
                f"Again, pred_len: {self.train_params['output_size']}. "
                "Once model is determined, use the tools provided to train the model. "
                "No additional text is allowed."
            )
        return query_NN

    def _refine_nn(self):
        last_epoch_loss_log_path = "/root/autodl-tmp/Zihang/llm_function_calling/revise_2_results/logs/check_nan_loss.txt"
        with open(last_epoch_loss_log_path, "r", encoding="utf-8") as f:
            self.HR_record_0 = f.read()
        if self.need_train and len(self.responses["train_tool_call"]) > 0 and len(self.responses["train_results"]) > 0:
            if self.fe_agent is not None:
                self.fe_agent.unload()
                self.HR_agent.load()
            if self.agent is not None:
                self.agent.unload()
                self.HR_agent.load()
            flag = True
            while flag:
                if "HR_start" not in self.timestamps:
                    _start_stage(self.timestamps, "HR")
                self._request_refinement()
                flag, self.HR_history, self.response, self.tool_call_response = _refinement_step(
                    self.HR_agent, self.tool_call, self.HR_history, self.responses, LOG_DIR
                )
                _end_stage(self.timestamps, "HR")

    def _request_refinement(self):
        HR_record_1 = str(self.responses["train_tool_call"][-1])
        HR_record_2 = str(self.responses["train_results"][-1])
        _write_log("HR_record_1.txt", HR_record_1, HR_LOG_DIR)

        _write_log("HR_record_2.txt", HR_record_2, HR_LOG_DIR)

        ### first step, get answer, check gradient explosion and valnishing
        self.tool_call, self.HR_history = self.HR_agent.chat_with_file(
            query=(
                "Analyze the results provided in the files."
            ),
            file_contents=[
                self.HR_record_0,
                HR_record_1,
                HR_record_2
            ],
            tools=[],
            history=self.HR_history
        )
        print("HR_history 1:", self.HR_history)

        self.tool_call, self.HR_history = self.HR_agent.chat_with_file(
            query=(
                "Analyze the tool call and its results in the context given. "
                "Based on the dislogue history of gradient analysis, if the results is not good enough, finetune the hyper parameters and use tools train the model again. "
                "You might need to change some of the hyperparameters if you need to retrain the model."
                "If the results are normal and good enough, just say 'good enough'."
            ),
            file_contents=[],
            tools=[generate_tools_tags(TOOLS["nn_train"])],
            history=self.HR_history
        )
        print("HR_history 2:", self.HR_history)

    def _ensemble(self):
        _start_stage(self.timestamps, "ensemble")

        if self.fe_agent is not None:
            self.fe_agent.unload()
            self.agent.load()
        if self.HR_agent is not None:
            self.HR_agent.unload()
            self.agent.load()
        response_ensemble, self.ensemble_history = self.agent.chat(
            query=self.user_prompt
                  + "Based on the user's requirements above, is it necessary to perform model ensembling on the trained models?"
                  + "Please do not provide any extra content; no additional word is allowed, only answer 'yes' or 'no'.",
            history=self.ensemble_history
        )
        self.responses["structural_output"] = response_ensemble
        print(response_ensemble)

        steps_ensemble = [x.strip() for x in response_ensemble.split(".") if x.strip()]
        print(self.steps)

        _write_log("ensemble_agent_output.txt", response_ensemble)

        _end_stage(self.timestamps, "ensemble")

        df_pred_results = pd.read_csv("/root/autodl-tmp/Zihang/llm_function_calling/data/saved_best_val/best_train_predictions.csv")
        if df_pred_results.shape[1] >= 3:
            self.result = run_ag_ensemble(
                train_path="/root/autodl-tmp/Zihang/llm_function_calling/data/saved_best_val/best_train_predictions.csv",
                val_path="/root/autodl-tmp/Zihang/llm_function_calling/data/saved_best_val/best_val_predictions.csv",
                test_path="/root/autodl-tmp/Zihang/llm_function_calling/data/saved_best_val/best_test_predictions.csv",
            )

    def _save_results(self):
        for name in ("FE", "DP", "NN", "NB", "HR"):
            if f"{name}_start" not in self.timestamps:
                for suffix in ("start", "end", "duration_sec"):
                    self.timestamps[f"{name}_{suffix}"] = ""

        for name in ("leader", "FE", "DP", "NN", "NB", "HR"):
            fill_module_gpu_defaults(self.timestamps, name)

        with open("./revise_1_results/logs/summary_output.txt", "w", encoding="utf-8") as f:
            for k, v in self.responses.items():
                f.write(f"# {k}\n")
                f.write(f"{v}\n\n")

        program_end = time.time()
        self.timestamps["program_end"] = program_end
        self.timestamps["program_duration_sec"] = program_end - self.program_start

        csv_path = "./revise_1_results/agent_timestamps.csv"

        # 保持原 CSV 的列顺序及范围。
        fieldnames = ["program_start"]
        for name in ("leader", "FE", "DP", "NN", "NB", "HR"):
            fieldnames.extend(f"{name}_{suffix}" for suffix in ("start", "end", "duration_sec"))
            for when in ("start", "end"):
                for metric in ("allocated", "reserved", "max_allocated", "max_reserved"):
                    fieldnames.append(f"{name}_{when}_gpu_{metric}_mb")
        fieldnames.extend(["program_end", "program_duration_sec"])

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow({k: self.timestamps.get(k, "") for k in fieldnames})

        clear_gpu_memory()
        print("Done.")


if __name__ == "__main__":
    workflow = ForecastWorkflow()
    workflow.run()
