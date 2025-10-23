import random
import re
import json
import os
from typing import List, Dict, Any, Tuple

from scripts.operators import Operator
from scripts.prompts.prompt import *
from scripts.memory_manager import MemoryManager

def _shorten(text: str, max_len: int = 160) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    title = re.sub(r'(?i)^\s*skill:\s*', '', lines[0])
    strategy = next((re.sub(r'(?i)^\s*strategy:\s*', '', ln) 
                     for ln in lines if ln.lower().startswith('strategy:')), "")
    s = f"{title} — {strategy}" if strategy else title
    s = re.sub(r'\s+', ' ', s).strip()
    return (s[:max_len].rstrip() + '…') if len(s) > max_len else s

def compact_skills(skills: List[str], max_count: int = 32, max_len: int = 160) -> List[str]:
    out, seen = [], set()
    for s in skills or []:
        short = _shorten(s, max_len=max_len)
        if not short:
            continue
        key = short.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(short)
        if len(out) >= max_count:
            break
    return out


class SharedMemory:
    def __init__(self, task: dict):
        self.goal = task.get("question") or task.get("problem")
        self.full_context = task.get("full_context", "")
        self.workflow_history = []

    def get(self, key: str, default=None):
        """
        Retrieve the value for a given key (attribute).
        If the key does not exist, return the default value.
        """
        return getattr(self, key, default)


class Coordinator:
    def __init__(self, agent_pool: List[Operator], is_test_mode: bool = False, memory_dir: str = "./memory"):
        self.agent_pool = {agent.agent_id: agent for agent in agent_pool}
        self.ability_profiles = {agent_id: {} for agent_id in self.agent_pool.keys()}
        self.is_test_mode = is_test_mode
        self.memory_manager = MemoryManager(memory_dir)
        print(f"Coordinator initialized with {len(agent_pool)} agents. Test Mode: {self.is_test_mode}")

    def get_capable_agents(self, role: str) -> List[Operator]:
        return [agent for agent in self.agent_pool.values() if agent.name == role]

    async def _execute_hotpotqa_workflow(self, initial_input: Dict[str, Any], shared_memory: 'SharedMemory') -> Tuple[Dict, List[Dict]]:
        question = initial_input.get("question")
        trace = []
        retriever_agent = self.get_capable_agents("Retriever")[0]
        
        retrieval_result = await retriever_agent(
            question=question,
            context=initial_input.get("context"),
            shared_memory=shared_memory,
        )

        step1_output = {"role": "Retriever", "output": retrieval_result.get("memory_delta", {}).get("shared", {})}
        shared_memory.workflow_history.append(step1_output)
        trace.append({
            "role": "Retriever", 
            "agent_id": retriever_agent.agent_id, 
            "input": initial_input, 
            "output": retrieval_result,
            "true_label": initial_input.get("supporting_facts",""),
        })

        retrieved_context = retrieval_result.get("context","")
        answer_results = []
        for i in range(1):
            answer_agent = self.get_capable_agents("AnswerGenerate")[i]
            
            final_result = await answer_agent(
                question=question, 
                context=retrieved_context, 
                shared_memory=shared_memory
            )
            
            answer_results.append(final_result)
            step_output = {"role": "AnswerGenerate", "output": final_result}
            shared_memory.workflow_history.append(step_output)
            trace.append({
                "role": "AnswerGenerate", 
                "agent_id": answer_agent.agent_id, 
                "input": {"question": question, "context": retrieved_context}, 
                "output": final_result,
                "true_label": initial_input.get("answer","")
            })

        return answer_results[0], trace
    
    async def _execute_gsm8k_workflow(self, initial_input: Dict[str, Any], shared_memory: 'SharedMemory') -> Tuple[Dict, List[Dict]]:
        question = initial_input.get("question")
        trace = []
        math_solver = self.get_capable_agents("MathSolver")[0]

        answer_result = await math_solver(
            question=question,
            context=initial_input.get("context"),
            shared_memory=shared_memory,
        )

        step1_output = {"role": "MathSolver", "output": answer_result.get("memory_delta", {}).get("shared", {})}
        shared_memory.workflow_history.append(step1_output)
        trace.append({
            "role": "MathSolver", 
            "agent_id": math_solver.agent_id, 
            "input": initial_input, 
            "output": answer_result.get("answer",""),
            "thought": answer_result.get("thought",""),
            "true_label": initial_input.get("answer",""),
            "cot": initial_input.get("cot","")
        })
        print(answer_result.get("thought",""))
        return answer_result, trace

    async def _execute_mbpp_workflow(self, initial_input: Dict[str, Any], shared_memory: 'SharedMemory') -> Tuple[Dict, List[Dict]]:
        trace = []
        problem = initial_input['prompt']
        entry_point = initial_input['entry_point']

        solutions = []
        print("--- MBPP Workflow Step 1: Generating 3 initial solutions ---")
        for i in range(1):
            code_generate_agent = self.get_capable_agents("CustomCodeGenerate")[i]
            result = await code_generate_agent(problem=problem, entry_point=entry_point, instruction=CODE_GENERATE_PROMPT, shared_memory=shared_memory)
            solutions.append(result)
            trace.append({"role": "CustomCodeGenerate", "agent_id": code_generate_agent.agent_id, "input": initial_input, "output": result})
        return solutions[0], trace

    async def execute_workflow(self, dataset: str, initial_input: Dict[str, Any]) -> Tuple[Dict, List[Dict]]:
        shared_memory = SharedMemory(task=initial_input)
        if dataset == "HotpotQA":
            final_answer_result, shared_memory.workflow_history = await self._execute_hotpotqa_workflow(initial_input, shared_memory)
        elif dataset == "GSM8K":
            final_answer_result, shared_memory.workflow_history = await self._execute_gsm8k_workflow(initial_input, shared_memory)
        elif dataset =="MBPP":
            final_answer_result, shared_memory.workflow_history = await self._execute_mbpp_workflow(initial_input, shared_memory)

        return final_answer_result, shared_memory.workflow_history


    async def update_and_reflect(self, trace: List[Dict], final_score: float):
        if self.is_test_mode:
            return
        print("\n--- Updating Profiles and Triggering Reflection ---")
        reflection_threshold = 0.7 
        for step in trace:
            agent_id = step.get("agent_id")
            if not agent_id: continue
            role = step["role"]
            if role not in self.ability_profiles[agent_id]:
                self.ability_profiles[agent_id][role] = {"score": 0.0, "experience_count": 0}
            profile = self.ability_profiles[agent_id][role]
            old_score, n = profile["score"], profile["experience_count"]
            new_score = (old_score * n + final_score) / (n + 1)
            profile["score"], profile["experience_count"] = new_score, n + 1
            if final_score < reflection_threshold:
                agent = self.agent_pool.get(agent_id)
                if agent:
                    await agent.reflect(interaction_trace=step)
        print("Updated Ability Profiles:", self.ability_profiles)