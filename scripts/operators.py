import asyncio
import concurrent.futures
import random
import sys
import traceback
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional, Any
import os
import json
import re

from tenacity import retry, stop_after_attempt, wait_fixed

from scripts.async_llm import AsyncLLM
from scripts.logs import logger
from scripts.formatter import BaseFormatter, FormatError, XmlFormatter, TextFormatter, CodeFormatter
from scripts.operator_an import *  

from scripts.prompts.prompt import *

from scripts.utils.code import (
    extract_test_cases_from_jsonl,
    test_case_2_test_function,
)


class Operator:
    def __init__(self, llm: AsyncLLM, name: str, agent_id: str, memory_dir: str):
        self.name = name
        self.llm = llm
        self.agent_id = agent_id
        self.memory_dir = memory_dir
        self.memory_file = os.path.join(self.memory_dir, f"{self.agent_id}.json")
        self.memory = self._load_memory()

    def _load_memory(self):
        try:
            with open(self.memory_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return {"skills": []}

    def _save_memory(self):
        with open(self.memory_file, "w", encoding="utf-8") as f:
            json.dump(self.memory, f, indent=4, ensure_ascii=False)
    
    def _shorten_one_line(self, text: str, max_words: int) -> str:
        if not text:
            return ""
        t = re.sub(r'^\s*(skill|strategy)\s*[:：-]\s*', '', text, flags=re.I)
        t = re.sub(r'^[\-\d\.\)\]]+\s*', '', t).strip()
        t = t.splitlines()[0]
        t = t.replace(':', ' ').replace('：', ' ').strip().strip('"\'')

        words = t.split()
        if len(words) > max_words:
            t = " ".join(words[:max_words])
        return t

    async def reflect(self, interaction_trace: dict):
        role       = interaction_trace.get("role", "")
        step_input = interaction_trace.get("input", {}) or {}
        step_out   = interaction_trace.get("output", {}) or {}
        true_label = interaction_trace.get("true_label", None)
        thought = interaction_trace.get("thought","")
        cot = interaction_trace.get("cot","")

        if role == "Retriever":
            pred_sp = (
                step_out.get("memory_delta", {}).get("shared", {}).get("supporting_facts")
                or step_out.get("output", {}).get("supporting_facts")
                or step_out.get("supporting_facts")
                or []
            )
            gold_sp = true_label or []
            set_pred = {(t, int(i)) for (t, i) in pred_sp}
            set_gold = {(t, int(i)) for (t, i) in gold_sp}
            inter    = list(set_pred & set_gold)
            if set_pred and set_pred == set_gold:
                match_kind = "exact"
            elif inter:
                match_kind = "partial"
            else:
                match_kind = "none"

            signals = {
                "role": "Retriever",
                "query": step_input.get("question", ""),
                "pred_supporting_facts": pred_sp,
                "gold_supporting_facts": gold_sp,
                "match_kind": match_kind,
                "overlap_count": len(inter),
            }

            exemplar = {
                "exact":   "Preserve title-index alignment; maintain high-precision selection.",
                "partial": "Add missing gold indices under matched titles before finalizing.",
                "none":    "Re-rank sources; realign titles; select exact gold indices."
            }[match_kind]

            reflection_prompt = RETRIEVAL_REFLECTION_PROMPT.format(signals=signals, exemplar=exemplar)

        elif role == "AnswerGenerate":
            pred_ans = (
                step_out.get("memory_delta", {}).get("shared", {}).get("answer")
                or step_out.get("answer")
                or step_out.get("response")
                or ""
            )
            gold_ans = true_label or ""
            npred, ngold = pred_ans, gold_ans
            if npred and npred == ngold:
                match_kind = "exact"
            elif npred and (npred in ngold or ngold in npred):
                match_kind = "partial"
            else:
                match_kind = "none"

            question = step_input.get("question", "")
            context  = step_input.get("context", "")
            if isinstance(context, str) and len(context) > 1200:
                context = context[:1200] + " ..."

            signals = {
                "role": "AnswerGenerate",
                "question": question,
                "context_hint": context[:400],
                "pred_answer": pred_ans,
                "gold_answer": gold_ans,
                "match_kind": match_kind,
            }

            exemplar = {
                "exact":   "Preserve canonical entity forms; verify final wording before output.",
                "partial": "Align terminology with gold; tighten span to exact answer phrase.",
                "none":    "Extract answer from strongest evidence; state exact phrase precisely."
            }[match_kind]

            reflection_prompt = ANSWER_REFLECTION_PROMPT.format(signals=signals, exemplar=exemplar)
        
        elif role == "MathSolver":
            to_int = lambda s: (int(m[-1]) if (m := re.findall(r"-?\d+", str(s or ""))) else None)
            toks  = lambda s: set(re.findall(r"[A-Za-z0-9]+", (s or "").lower()))

            pred_thought = thought
            pred_ans_int = step_out
            gold_ans_int = to_int(true_label)
            gold_cot     = cot
            overlap = (len(toks(pred_thought) & toks(gold_cot)) / (len(toks(gold_cot)) or 1)) if gold_cot else 0.0
            
            reflection_guidance_for_failure = (
                "The answer is wrong. Perform a root cause analysis by following these steps:\n"
                "1. **Pinpoint the Deviation:** Find the first specific step where the 'pred_thought' logically deviates from the 'gold_cot'.\n"
                "2. **Identify the Error:** Clearly state the nature of the error (e.g., 'misinterpreted a percentage calculation as fixed instead of dynamic', 'used wrong variable', 'arithmetic error').\n"
                "3. **Generalize the Lesson:** Based on this specific error, create a single, general, and imperative skill to prevent this type of mistake in future problems."
            )

            signals = {
                "role": "MathSolver",
                "question": (step_input.get("question","")[:400]),
                "pred_answer": pred_ans_int,
                "gold_answer": gold_ans_int,
                "cot_overlap": round(overlap, 2),
                "pred_thought_head": pred_thought[:400],
                "gold_cot_head": (gold_cot or "")[:400],
            }
            reflection_prompt = MATH_REFLECTION_PROMPT.format(
                signals=json.dumps(signals, ensure_ascii=False),
                guidance=reflection_guidance_for_failure
            )
        else:
            signals = {"role": role}
            reflection_prompt = (
                "Return ONLY one imperative skill (<=14 words). "
                "Verb-first; no headings, no lists, no explanations.\n\n"
                f"Signals:\n{json.dumps(signals, ensure_ascii=False)}\n\n"
                "Skill:"
            )

        resp = await self._fill_node(GenerateOp, reflection_prompt, mode="single_fill")
        raw = (resp.get("response") or resp.get("generator") or "").strip()
        new_skill = self._shorten_one_line(raw, max_words=14)
        if not new_skill:
            return

        skills = self.memory.setdefault("skills", [])
        if new_skill not in skills and all(new_skill.lower() not in s.lower() for s in skills):
            skills.append(new_skill)
            self._save_memory()
            logger.info(f"Agent {self.agent_id} ({self.name}) learned a new skill: {new_skill}")

    async def __call__(self, *args, **kwargs):
        shared_memory = kwargs.get("shared_memory")
        raise NotImplementedError

    def _format_shared_memory(self, shared_memory: Optional[dict]) -> str:
        if not shared_memory:
            return ""
        lines = []

        def _flatten(prefix, obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    _flatten(f"{prefix}{k}.", v)
            elif isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj[:20]): 
                    lines.append(f"- {prefix}[{i}] {str(v)[:300]}")
            else:
                lines.append(f"- {prefix}{str(obj)[:300]}")

        _flatten("", shared_memory)
        return "\n".join(lines[:60])

    async def _fill_node(self, op_class, prompt, mode=None, shared_memory=None, **extra_kwargs):
        skills_block = ""
        if self.memory.get("skills"):
            skills_block = (
                "You have the following skills from your past experience:\n- "
                + "\n- ".join(self.memory["skills"])
                + "\n\n"
            )
        shared_block = ""
        prompt_with_memory = (
            f"{skills_block}{shared_block}"
            f"Now, please perform your current task.\n"
            f"{prompt}"
        ) if (skills_block or shared_block) else prompt

        formatter = self._create_formatter(op_class, mode, **extra_kwargs)
        try:
            if formatter:
                response = await self.llm.call_with_format(prompt_with_memory, formatter)
            else:
                response = await self.llm(prompt_with_memory)
            return response if isinstance(response, dict) else {"response": response}
        except FormatError as e:
            print(f"Format error in {self.name}: {str(e)}")
            return {"error": str(e)}

    def _create_formatter(self, op_class, mode=None, **extra_kwargs) -> Optional[BaseFormatter]:
        if mode == "xml_fill":
            return XmlFormatter.from_model(op_class)
        elif mode == "code_fill":
            function_name = extra_kwargs.get("function_name")
            return CodeFormatter(function_name=function_name)
        elif mode == "single_fill":
            return TextFormatter()
        else:
            return None


class Custom(Operator):
    def __init__(self, llm: AsyncLLM, agent_id: str, name: str = "Custom"):
        super().__init__(llm, name, agent_id)

    async def __call__(self, input, instruction, *, shared_memory: Optional[dict] = None):
        prompt = instruction + input
        response = await self._fill_node(GenerateOp, prompt, mode="single_fill", shared_memory=shared_memory)
        response = response if isinstance(response, dict) else {"response": response}
        memory_delta = {
            "shared": {
                "evidence": [
                    {
                        "context_head": str(response.get("response", ""))[:400],
                        "source": "custom",
                    }
                ]
            },
            "private": {"notes": ["Custom gathered raw context for QA."]},
        }
        response["memory_delta"] = memory_delta
        return response


class Retriever(Operator):
    def __init__(self, llm: AsyncLLM, agent_id: str, name: str = "Retriever", memory_dir: str = "./memory"):
        super().__init__(llm, name, agent_id, memory_dir)

    async def __call__(
        self,
        input: Optional[Any] = None,
        *,
        question: Optional[str] = None,
        context: Optional[List[List[Any]]] = None,
        shared_memory: Optional[dict] = None
    ) -> Dict[str, Any]:
        question = question or (isinstance(input, dict) and input.get("question")) or ""
        context  = context  or (isinstance(input, dict) and input.get("context"))  or []

        prompt = RETRIEVER_HOTPOTQA_PROMPT.format(
            question=question,
            context_json=json.dumps(context, ensure_ascii=False),
        )
        raw = await self._fill_node(RetrieverOp, prompt, mode="single_fill", shared_memory=shared_memory)

        def parse_sp(raw: Any) -> List[Tuple[str, int]]:
            if hasattr(raw, "sp"):
                sp = getattr(raw, "sp")
            elif isinstance(raw, dict):
                if "sp" in raw:
                    sp = raw["sp"]
                else:
                    resp = raw.get("response", "")
                    try:
                        sp = (resp if isinstance(resp, dict) else json.loads(resp)).get("sp", [])
                    except Exception:
                        sp = []
            elif isinstance(raw, str):
                try:
                    sp = json.loads(raw).get("sp", [])
                except Exception:
                    sp = []
            else:
                sp = []

            out, seen = [], set()
            for item in sp or []:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    title = str(item[0]).strip()
                    try:
                        idx = int(item[1])
                    except Exception:
                        continue
                    if title and idx >= 0 and (title, idx) not in seen:
                        seen.add((title, idx))
                        out.append((title, idx))
            return out

        def derive_from_sp(sp: List[Tuple[str, int]], context: List[List[Any]]):
            title2sents: Dict[str, List[str]] = {str(t): (s if isinstance(s, list) else [str(s)]) for t, s in context}
            idx_map: Dict[str, List[int]] = {}
            for t, i in sp:
                idx_map.setdefault(t, []).append(i)
            selected_indices = [(t, sorted(set(idxs))) for t, idxs in idx_map.items()]
            selected_context, pieces = [], []
            for t, idxs in selected_indices:
                sents = title2sents.get(t, [])
                chosen = [sents[i] for i in idxs if 0 <= i < len(sents)]
                if chosen:
                    selected_context.append((t, chosen))
                    pieces.extend(chosen)
            concat_ctx = "\n".join(pieces)
            return selected_indices, selected_context, concat_ctx

        sp = parse_sp(raw)
        selected_indices, selected_context, concat_ctx = derive_from_sp(sp, context)

        memory_delta = {
            "shared": {
                "supporting_facts": sp
            },
            "private": {
                "notes": [f"{self.agent_id} selected {len(sp)} supporting facts."],
                "last_query": question[:200]
            }
        }

        return {
            "sp": sp,
            "selected_indices": selected_indices,
            "selected_context": selected_context,
            "context": concat_ctx,
            "memory_delta": memory_delta
        }


class AnswerGenerate(Operator):
    def __init__(self, llm: AsyncLLM, agent_id: str, name: str = "AnswerGenerate", memory_dir: str = "./memory"):
        super().__init__(llm, name, agent_id, memory_dir)

    async def __call__(self, question: str, context: str, **kwargs) -> Dict:
        prompt = ANSWER_GENERATION_PROMPT.format(question=question, context=context)
        response = await self._fill_node(
            AnswerGenerateOp,
            prompt,
            mode="xml_fill",
            shared_memory=kwargs.get("shared_memory"),
        )

        memory_delta: Dict[str, Any] = {}
        memory_delta = {
            "shared": {"answer": response['answer']},
            "private": {
            },
        }
        response["memory_delta"] = memory_delta
        return response


class CustomCodeGenerate(Operator):
    def __init__(self, llm: AsyncLLM, agent_id: str, name: str = "CustomCodeGenerate", memory_dir: str = "./memory"):
        super().__init__(llm, name, agent_id, memory_dir)

    async def __call__(self, problem, entry_point, instruction, *, shared_memory: Optional[dict] = None):
        prompt = instruction + problem
        response = await self._fill_node(
            GenerateOp, prompt, mode="code_fill", function_name=entry_point, shared_memory=shared_memory
        )
        return response


class ScEnsemble(Operator):
    def __init__(self, llm: AsyncLLM, agent_id: str, name: str = "ScEnsemble", memory_dir: str = "./memory"):
        super().__init__(llm, name, agent_id, memory_dir)

    async def __call__(
        self, solutions: List[str], problem: str, shared_memory: Optional[dict] = None
    ) -> Dict[str, Any]:
        answer_mapping: Dict[str, int] = {}
        solution_text = ""
        for index, solution in enumerate(solutions):
            answer_mapping[chr(65 + index)] = index
            solution_text += f"{chr(65 + index)}: \n{str(solution)}\n\n\n"

        prompt = SC_ENSEMBLE_PROMPT.format(question=problem, solutions=solution_text)
        response = await self._fill_node(
            ScEnsembleOp, prompt, mode="xml_fill", shared_memory=shared_memory
        )

        answer = (response.get("solution_letter", "") or "").strip().upper()
        idx = answer_mapping.get(answer, 0)
        selected = solutions[idx]

        memory_delta = {
            "private": {"notes": [f"ScEnsemble selected option {answer or 'A'} from {len(solutions)} candidates."]},
        }
        return {"response": selected, "memory_delta": memory_delta}


def run_code(code):
    try:
        global_namespace = {}
        disallowed_imports = [
            "os",
            "sys",
            "subprocess",
            "multiprocessing",
            "matplotlib",
            "seaborn",
            "plotly",
            "bokeh",
            "ggplot",
            "pylab",
            "tkinter",
            "PyQt5",
            "wx",
            "pyglet",
        ]
        for lib in disallowed_imports:
            if f"import {lib}" in code or f"from {lib}" in code:
                logger.info("Detected prohibited import: %s", lib)
                return "Error", f"Prohibited import: {lib} and graphing functionalities"
        exec(code, global_namespace)
        if "solve" in global_namespace and callable(global_namespace["solve"]):
            result = global_namespace["solve"]()
            return "Success", str(result)
        else:
            return "Error", "Function 'solve' not found"
    except Exception as e:
        exc_type, exc_value, exc_traceback = sys.exc_info()
        tb_str = traceback.format_exception(exc_type, exc_value, exc_traceback)
        return "Error", f"Execution error: {str(e)}\n{''.join(tb_str)}"


class Programmer(Operator):
    def __init__(self, llm: AsyncLLM, agent_id: str, name: str = "Programmer"):
        super().__init__(llm, name, agent_id)
        self.process_pool = concurrent.futures.ProcessPoolExecutor(max_workers=1)

    def __del__(self):
        """确保对象被销毁时，进程池被关闭"""
        if hasattr(self, "process_pool"):
            self.process_pool.shutdown(wait=True)

    async def exec_code(self, code, timeout=30):
        """异步执行代码，并处理超时。"""
        loop = asyncio.get_running_loop()
        try:
            future = loop.run_in_executor(self.process_pool, run_code, code)
            result = await asyncio.wait_for(future, timeout=timeout)
            return result
        except asyncio.TimeoutError:
            future.cancel()
            import gc

            gc.collect()
            return "Error", "Code execution timed out"
        except concurrent.futures.process.BrokenProcessPool:
            self.process_pool.shutdown(wait=False)
            self.process_pool = concurrent.futures.ProcessPoolExecutor(max_workers=1)
            return "Error", "Process pool broken, try again"
        except Exception as e:
            return "Error", f"Unknown error: {str(e)}"

    async def code_generate(self, problem, analysis, feedback, mode, *, shared_memory: Optional[dict] = None):
        """Asynchronous method to generate code."""
        prompt = PYTHON_CODE_VERIFIER_PROMPT.format(problem=problem, analysis=analysis, feedback=feedback)
        response = await self._fill_node(
            CodeGenerateOp, prompt, mode, function_name="solve", shared_memory=shared_memory
        )
        return response

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
    async def __call__(self, problem: str, analysis: str = "None", *, shared_memory: Optional[dict] = None):
        """Call method, generate code and execute, retry up to 3 times."""
        code = None
        output = None
        feedback = ""
        status = "Error"
        for i in range(3):
            code_response = await self.code_generate(
                problem, analysis, feedback, mode="code_fill", shared_memory=shared_memory
            )
            code = code_response.get("code")
            if not code:
                return {"code": code, "output": "No code generated"}
            status, output = await self.exec_code(code)
            if status == "Success":
                return {"code": code, "output": output}
            else:
                print(f"Execution error on attempt {i + 1}, error message: {output}")
                feedback = (
                    f"\nThe result of the error from the code you wrote in the previous round:\n"
                    f"Code: {code}\n\nStatus: {status}, {output}"
                )

        import gc

        gc.collect()
        return {"code": code, "output": output, "status": status}


class Test(Operator):
    def __init__(self, llm: AsyncLLM, agent_id: str, name: str = "Test", memory_dir: str = "./memory"):
        super().__init__(llm, name, agent_id, memory_dir)

    def exec_code(self, solution, entry_point):
        test_cases = extract_test_cases_from_jsonl(entry_point)
        fail_cases = []
        for test_case in test_cases:
            test_code = test_case_2_test_function(solution, test_case, entry_point)
            try:
                exec(test_code, globals())
            except AssertionError as e:
                exc_type, exc_value, exc_traceback = sys.exc_info()
                tb_str = traceback.format_exception(exc_type, exc_value, exc_traceback)
                with open("tester.txt", "a") as f:
                    f.write("test_error of " + entry_point + "\n")
                error_infomation = {
                    "test_fail_case": {
                        "test_case": test_case,
                        "error_type": "AssertionError",
                        "error_message": str(e),
                        "traceback": tb_str,
                    }
                }
                fail_cases.append(error_infomation)
            except Exception as e:
                with open("tester.txt", "a") as f:
                    f.write(entry_point + " " + str(e) + "\n")
                return {"exec_fail_case": str(e)}
        if fail_cases != []:
            return fail_cases
        else:
            return "no error"

    async def __call__(self, problem, solution, entry_point, test_loop: int = 3, *, shared_memory: Optional[dict] = None):
        for _ in range(test_loop):
            result = self.exec_code(solution, entry_point)
            if result == "no error":
                return {"result": True, "solution": solution}
            elif "exec_fail_case" in result:
                result = result["exec_fail_case"]
                prompt = REFLECTION_ON_PUBLIC_TEST_PROMPT.format(
                    problem=problem, solution=solution, exec_pass=f"executed unsuccessfully, error: \n {result}", test_fail="executed unsucessfully"
                )
                response = await self._fill_node(ReflectionTestOp, prompt, mode="code_fill", shared_memory=shared_memory)
                solution = response["response"]
            else:
                prompt = REFLECTION_ON_PUBLIC_TEST_PROMPT.format(
                    problem=problem, solution=solution, exec_pass="executed successfully", test_fail=result
                )
                response = await self._fill_node(ReflectionTestOp, prompt, mode="code_fill", shared_memory=shared_memory)
                solution = response["response"]
        result = self.exec_code(solution, entry_point)
        if result == "no error":
            return {"result": True, "solution": solution}
        else:
            return {"result": False, "solution": solution}


class Format(Operator):
    def __init__(self, llm: AsyncLLM, agent_id: str, name: str = "Format"):
        super().__init__(llm, name, agent_id)

    async def __call__(self, problem, solution, mode: str = None, *, shared_memory: Optional[dict] = None):
        prompt = FORMAT_PROMPT.format(problem_description=problem, solution=solution)
        response = await self._fill_node(FormatOp, prompt, mode, shared_memory=shared_memory)
        return response


class Review(Operator):
    def __init__(self, llm: AsyncLLM, agent_id: str, name: str = "Review"):
        super().__init__(llm, name, agent_id)

    async def __call__(self, problem, solution, mode: str = None, *, shared_memory: Optional[dict] = None):
        prompt = REVIEW_PROMPT.format(problem=problem, solution=solution)
        response = await self._fill_node(ReviewOp, prompt, mode="xml_fill", shared_memory=shared_memory)
        return response


class Revise(Operator):
    def __init__(self, llm: AsyncLLM, agent_id: str, name: str = "Revise"):
        super().__init__(llm, name, agent_id)

    async def __call__(self, problem, solution, feedback, mode: str = None, *, shared_memory: Optional[dict] = None):
        prompt = REVISE_PROMPT.format(problem=problem, solution=solution, feedback=feedback)
        response = await self._fill_node(ReviseOp, prompt, mode="xml_fill", shared_memory=shared_memory)
        return response


class MdEnsemble(Operator):
    def __init__(self, llm: AsyncLLM, agent_id: str, name: str = "MdEnsemble", vote_count: int = 5):
        super().__init__(llm, name, agent_id)
        self.vote_count = vote_count

    @staticmethod
    def shuffle_answers(solutions: List[str]) -> Tuple[List[str], Dict[str, str]]:
        shuffled_solutions = solutions.copy()
        random.shuffle(shuffled_solutions)
        answer_mapping = {chr(65 + i): solutions.index(solution) for i, solution in enumerate(shuffled_solutions)}
        return shuffled_solutions, answer_mapping

    async def __call__(
        self,
        solutions: List[str],
        problem: str,
        mode: str = None,
        *,
        shared_memory: Optional[dict] = None,
    ) -> Dict[str, Any]:
        logger.info(f"solution count: {len(solutions)}")
        all_responses: List[int] = []
        vote_detail: List[str] = []

        for _ in range(self.vote_count):
            shuffled_solutions, answer_mapping = self.shuffle_answers(solutions)
            solution_text = ""
            for index, solution in enumerate(shuffled_solutions):
                solution_text += f"{chr(65 + index)}: \n{str(solution)}\n\n\n"
            prompt = MD_ENSEMBLE_PROMPT.format(solutions=solution_text, question=problem)
            response = await self._fill_node(MdEnsembleOp, prompt, mode="xml_fill", shared_memory=shared_memory)
            answer = (response.get("solution_letter", "A") or "A").strip().upper()
            if answer in answer_mapping:
                original_index = answer_mapping[answer]
                all_responses.append(original_index)
                vote_detail.append(answer)

        most_frequent_index = Counter(all_responses).most_common(1)[0][0] if all_responses else 0
        final_answer = solutions[most_frequent_index]

        histogram = dict(Counter(vote_detail))
        memory_delta = {"private": {"notes": [f"MdEnsemble votes: {histogram} -> pick idx {most_frequent_index}."]}}

        return {"solution": final_answer, "memory_delta": memory_delta}

class MathSolver(Operator):
    def __init__(self, llm: AsyncLLM, agent_id: str, name: str = "MathSolver", memory_dir: str = "./memory"):
        super().__init__(llm, name, agent_id, memory_dir)

    async def __call__(self, question: str, context: str, **kwargs) -> Dict:
        prompt = MATH_SOLVER_PROMPT.format(question=question)
        response = await self._fill_node(
            MathSolverOp,
            prompt,
            mode="xml_fill",
            shared_memory=kwargs.get("shared_memory"),
        )
        print(response)
        memory_delta: Dict[str, Any] = {}
        memory_delta = {
            "shared": {"answer": response['answer'],
                        "thought": response["thought"]
            },
            "private": {
            },
        }
        response["memory_delta"] = memory_delta
        return response
