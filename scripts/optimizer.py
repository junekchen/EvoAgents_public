import asyncio
import time
import json
import pandas as pd
from datetime import datetime
from typing import List, Literal, Dict
import os
import re
from typing import Any, Dict, List, Tuple, Union

from pydantic import BaseModel, Field

from scripts.evaluator import Evaluator
from scripts.optimizer_utils.convergence_utils import ConvergenceUtils
from scripts.optimizer_utils.data_utils import DataUtils
from scripts.optimizer_utils.evaluation_utils import EvaluationUtils
from scripts.optimizer_utils.experience_utils import ExperienceUtils
from scripts.optimizer_utils.graph_utils import GraphUtils
from scripts.async_llm import create_llm_instance
from scripts.formatter import XmlFormatter, FormatError
from scripts.logs import logger

from scripts.coordinator import Coordinator
from scripts.operators import *
from scripts.memory_manager import MemoryManager 

QuestionType = Literal["math", "code", "qa"]
OptimizerType = Literal["Graph", "Test", "Evolve", "EvolveTest"]


class GraphOptimize(BaseModel):
    modification: str = Field(default="", description="modification")
    graph: str = Field(default="", description="graph")
    prompt: str = Field(default="", description="prompt")


class LLMProxy:
    """给底层 LLM 增加默认生成参数（如 temperature、top_p），并转发其它属性。"""
    def __init__(self, llm, **defaults):
        self._llm = llm
        self._defaults = dict(defaults)

    async def __call__(self, *args, **kwargs):
        merged = {**self._defaults, **kwargs}
        return await self._llm(*args, **merged)

    def __getattr__(self, name):
        return getattr(self._llm, name)

ROLE_TEMP = {
    "Retriever": 0.3,
    "AnswerGenerate": 0.4,
    "ScEnsemble": 0.1,
    "Programmer": 0.2,
    "CustomCodeGenerate": 0.3,
    "Custom": 0.3,
    "Test": 0.1,
    "MathSolver": 0.4,
}

ROLE_VARIANT_TEMPS = {
    "AnswerGenerate": [0.3, 0.3, 0.3],
    "Programmer": [0.2, 0.4, 0.6],
    "CustomCodeGenerate": [0.3, 0.5, 0.7],
}


class Optimizer:
    def __init__(
        self,
        dataset: str,
        question_type: QuestionType,
        opt_llm_config,
        exec_llm_config,
        operators: List,
        sample: int,
        check_convergence: bool = False,
        optimized_path: str = None,
        initial_round: int = 1,
        max_rounds: int = 20,
        validation_rounds: int = 5,
        memory_load_path: str = None,
        mode: str = "Evolve"
    ) -> None:
        self.optimize_llm_config = opt_llm_config
        self.optimize_llm = create_llm_instance(self.optimize_llm_config)
        self.execute_llm_config = exec_llm_config
        self.execute_llm = create_llm_instance(self.execute_llm_config)

        self.dataset = dataset
        self.type = question_type
        self.check_convergence = check_convergence

        self.graph = None
        self.operators = operators

        self.root_path = f"{optimized_path}/{self.dataset}"
        self.sample = sample
        self.top_scores = []
        self.round = initial_round
        self.max_rounds = max_rounds
        self.validation_rounds = validation_rounds

        self.graph_utils = GraphUtils(self.root_path)
        self.data_utils = DataUtils(self.root_path)
        self.experience_utils = ExperienceUtils(self.root_path)
        self.evaluation_utils = EvaluationUtils(self.root_path)
        self.convergence_utils = ConvergenceUtils(self.root_path)

        if mode == "Evolve":
            self.is_test_mode = False
        elif mode == "EvolveTest":
            self.is_test_mode = True

        if memory_load_path:
            self.run_dir = memory_load_path
            self.memory_load_path = os.path.join(self.run_dir, "memory")
            print(f"Loading memories from: {self.memory_load_path}")
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_dir = os.path.join(self.root_path, "evolution_runs", f"run_{timestamp}")
            os.makedirs(self.run_dir, exist_ok=True)
            print(f"All logs and results for this run will be saved in: {self.run_dir}")
            self.memory_load_path = os.path.join(self.run_dir, "memory")
            os.makedirs(self.memory_load_path, exist_ok=True)

        self._initialize_evolution_components(is_test_mode=self.is_test_mode)
        

    def _initialize_evolution_components(self, is_test_mode: bool = False):
        print(f"--- Initializing Agent Pool and Coordinator (Test Mode: {is_test_mode}) ---")

        OPERATOR_CLASS_MAP = {
            "Programmer": Programmer, "Test": Test, "AnswerGenerate": AnswerGenerate,
            "Custom": Custom, "ScEnsemble": ScEnsemble, "CustomCodeGenerate": CustomCodeGenerate, "Retriever": Retriever, "MathSolver": MathSolver
        }

        specs = []  # [(agent_class, agent_id)]
        for op_name in self.operators:
            if op_name in OPERATOR_CLASS_MAP:
                agent_class = OPERATOR_CLASS_MAP[op_name]
                num_instances = 3 if op_name in ["Programmer", "AnswerGenerate", "CustomCodeGenerate"] else 1
                for i in range(num_instances):
                    agent_id = f"{op_name.lower()}_{i+1}"
                    specs.append((agent_class, agent_id))

        shared_path = os.path.join(self.memory_load_path, "_shared.json")
        for _, agent_id in specs:
            agent_path = os.path.join(self.memory_load_path, f"{agent_id}.json")

        self.agent_pool = []
        for agent_class, agent_id in specs:
            if agent_class in ROLE_VARIANT_TEMPS:
                temp = ROLE_VARIANT_TEMPS[op_name][i % len(ROLE_VARIANT_TEMPS[op_name])]
            else:
                temp = ROLE_TEMP.get(op_name, 0.2)
            llm_for_agent = LLMProxy(self.execute_llm, temperature=temp, top_p=1.0)
            agent = agent_class(llm=llm_for_agent, agent_id=agent_id, memory_dir=self.memory_load_path)
            if self.memory_load_path:
                agent.memory_file = os.path.join(self.memory_load_path, f"{agent_id}.json")
                agent.memory = agent._load_memory()
                if agent.memory.get("skills"):
                    print(f"  - Loaded {len(agent.memory['skills'])} skills for agent {agent.agent_id}")
            self.agent_pool.append(agent)

        self.coordinator = Coordinator(agent_pool=self.agent_pool, is_test_mode=self.is_test_mode, memory_dir=self.memory_load_path)

        try:
            self.coordinator.memory_manager = MemoryManager(self.memory_load_path)
            if hasattr(self.coordinator.memory_manager, "ensure_initialized"):
                self.coordinator.memory_manager.ensure_initialized()
        except Exception as e:
            print(f"[WARN] Failed to bind Coordinator MemoryManager to {self.memory_load_path}: {e}")

    def optimize(self, mode: OptimizerType = "Graph"):
        if mode == "Test":
            test_n = 1
            for _ in range(test_n):
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                _ = loop.run_until_complete(self.test())
            return None

        elif mode == "Evolve":
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._run_evolution_loop())
            return None

        elif mode == "EvolveTest":
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._run_evolve_test())
            return None

    async def _run_evolution_loop(self):
        print(f"--- Starting Evolution Loop for dataset: {self.dataset} ---")
        temp_evaluator = Evaluator(eval_path="")
        BENCHMARK_MAP = temp_evaluator.dataset_configs
        
        if self.dataset not in BENCHMARK_MAP:
            raise ValueError(f"Benchmark for {self.dataset} not found in BENCHMARK_MAP.")
        benchmark_class = BENCHMARK_MAP[self.dataset]
        benchmark = benchmark_class(name=self.dataset, file_path="", log_path=self.run_dir)

        data_path = f"data/datasets/{self.dataset.lower()}_validate.jsonl"
        tasks = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                tasks.append(json.loads(line))

        tasks_to_run = tasks

        all_results_for_csv = []
        for i, task in enumerate(tasks_to_run):
            print(f"\n--- [Round {i+1}/{len(tasks_to_run)}] Evolving on task ---")

            if self.dataset == "HotpotQA":
                question, context = build_q_ctx(task)
                initial_input = {
                    "question": question,
                    "context": context,
                    "dataset": "HotpotQA", 
                    "source_id": task.get("_id")
                }
            else:
                initial_input = task.copy()

            final_result, trace = await self.coordinator.execute_workflow(
                dataset=self.dataset,
                initial_input=initial_input
            )
            prediction = final_result.get("response") or final_result.get("answer")
            cost = final_result.get("cost","")
            print(prediction)
 
            result_tuple = await benchmark.evaluate_evlove_problem(task, prediction, trace)
            all_results_for_csv.append(result_tuple)
            score_index = benchmark.get_result_columns().index("score")
            numeric_score = result_tuple[score_index]
            print(f"Task finished. Score: {numeric_score:.4f}")
 
            await self.coordinator.update_and_reflect(trace, numeric_score)

        print(f"\n--- Evolution Loop Finished ---")
        columns = benchmark.get_result_columns()
        average_score, _, _ = benchmark.save_results_to_csv(all_results_for_csv, columns)
        print(f"Final Average Score: {average_score:.4f}")

        profiles_path = os.path.join(self.run_dir, "final_ability_profiles.json")
        with open(profiles_path, 'w', encoding='utf-8') as f:
            json.dump(self.coordinator.ability_profiles, f, indent=2)
        print(f"Final ability profiles saved to: {profiles_path}")

    async def _run_evolve_test(self):
        print(f"--- Starting Final Test on Evolved Agents for dataset: {self.dataset} ---")

        if not self.memory_load_path or not os.path.isdir(self.memory_load_path):
            raise ValueError(
                "EvolveTest requires `memory_load_path` to point to a trained run's memory folder, "
                "e.g., optimized/HotpotQA/evolution_runs/run_YYYYmmdd_HHMMSS/memory"
            )

        try:
            self.coordinator.mm = MemoryManager(self.memory_load_path)
        except Exception as e:
            print(f"[WARN] Failed to bind Coordinator MemoryManager to {self.memory_load_path}: {e}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        test_run_dir = os.path.join(self.root_path, "final_test_results", f"run_{timestamp}")
        os.makedirs(test_run_dir, exist_ok=True)
        print(f"All test results for this run will be saved in: {test_run_dir}")

        temp_evaluator = Evaluator(eval_path="")
        BENCHMARK_MAP = temp_evaluator.dataset_configs
        if self.dataset not in BENCHMARK_MAP:
            raise ValueError(f"Benchmark for {self.dataset} not found.")
        benchmark_class = BENCHMARK_MAP[self.dataset]

        test_data_path = f"data/datasets/{self.dataset.lower()}_test.jsonl"
        benchmark = benchmark_class(name=self.dataset, file_path=test_data_path, log_path=self.run_dir)

        tasks = await benchmark.load_data()
        tasks_to_run = tasks

        all_results_for_csv = []
        for i, task in enumerate(tasks_to_run):
            print(f"\n--- [Test Case {i+1}/{len(tasks_to_run)}] ---")
            if self.dataset == "HotpotQA":
                question, context = build_q_ctx(task)
                initial_input = {
                    "question": question,
                    "context": context,
                    "dataset": "HotpotQA",
                    "source_id": task.get("_id")
                }
            else:
                initial_input = task.copy()

            final_result, trace = await self.coordinator.execute_workflow(
                dataset=self.dataset,
                initial_input=initial_input
            )

            prediction = final_result.get("response") or final_result.get("answer")
            cost = final_result.get("cost","")

            result_tuple = await benchmark.evaluate_evlove_problem(task, prediction, trace)
            all_results_for_csv.append(result_tuple)
            score_index = benchmark.get_result_columns().index("score")
            numeric_score = result_tuple[score_index]
            print(f"{i+1} Task finished. Score: {numeric_score:.4f}")

        print(f"\n--- Final Test Finished ---")
        columns = benchmark.get_result_columns()
        average_score, _, _ = benchmark.save_results_to_csv(all_results_for_csv, columns)
        print(f"Final Average Score on Test Set: {average_score:.4f}")


def build_q_ctx(task):
    """
    仅返回两部分：
      - question: str
      - context: List[[title, [sent0, sent1, ...]], ...]
    会尽量保持/规整原始 HotpotQA 结构，保证句子索引稳定。
    """
    q = (task.get("question") or task.get("problem") or task.get("prompt") or "").strip()
    raw = task.get("context", [])
    context = []

    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                title = "" if item[0] is None else str(item[0]).strip()
                sents = item[1] if isinstance(item[1], list) else [str(item[1]).strip()]
            elif isinstance(item, dict) and "title" in item:
                title = str(item.get("title", "")).strip()
                text = item.get("text", [])
                sents = text if isinstance(text, list) else [str(text).strip()]
            elif isinstance(item, str):
                title, sents = "", [item.strip()]
            else:
                title, sents = "", [str(item).strip()]
            sents = [str(s).strip() for s in sents if isinstance(s, str) and s.strip()]
            if sents:
                context.append([title, sents])

    elif isinstance(raw, str):
        context = [["", [raw.strip()]]]
    else:
        context = [["", [str(raw).strip()]]]

    return q, context