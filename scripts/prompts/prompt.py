ANSWER_GENERATION_PROMPT = """
Based on the provided context, please answer the following question.
Think step by step and solve the problem.
1. In the "thought" field, explain your thinking process for how you used the context to find the answer.
2. In the "answer" field, provide the final answer concisely and clearly.

Context:
---
{context}
---
Question: {question}
"""


FORMAT_PROMPT = """
For the question described as {problem_description},
please extract a short and concise answer contains only one word/few words from the following solution: {solution}.
Make sure there are no additional comments or explanations in your response.
"""

SC_ENSEMBLE_PROMPT = """
Given the question described as follows: {question}
Several solutions have been generated to address the given question. They are as follows:
{solutions}

Carefully evaluate these solutions and identify the answer that appears most frequently across them. This consistency in answers is crucial for determining the most reliable solution.

In the "thought" field, provide a detailed explanation of your thought process. In the "solution_letter" field, output only the single letter ID (A, B, C, etc.) corresponding to the most consistent solution. Do not include any additional text or explanation in the "solution_letter" field.
"""

PYTHON_CODE_VERIFIER_PROMPT = """
You are a professional Python programmer. Your task is to write complete, self-contained code based on a given mathematical problem and output the answer. The code should include all necessary imports and dependencies, and be ready to run without additional setup or environment configuration.

Problem description: {problem}
Other analysis: {analysis}
{feedback}

Your code should:
1. Implement the calculation steps described in the problem.
2. Define a function named `solve` that performs the calculation and returns the result. The `solve` function should not require any input parameters; instead, it should obtain all necessary inputs from within the function or from globally defined variables.
3. `solve` function return the final calculation result.

Please ensure your code is efficient, well-commented, and follows Python best practices. The output should be limited to basic data types such as strings, integers, and floats. It is prohibited to transmit images or other file formats. The code output is intended for a text-based language model.
"""

REFLECTION_ON_PUBLIC_TEST_PROMPT = """
Given a code problem and a python code solution which failed to pass test or execute, you need to analyze the reason for the failure and propose a better code solution.: 
### problem
{problem}

### Code Solution
{solution}

### Execution Result
{exec_pass}

#### Failed Test Case
{test_fail}

Please provide a reflection on the failed test cases and code solution, followed by a better code solution without any additional text or test cases.
"""

MD_ENSEMBLE_PROMPT = """
Given the question described as follows: {question}
Several solutions have been generated to address the given question. They are as follows:
{solutions}

Carefully evaluate these solutions and identify the solution that is more capable of solving the problem compared to other solutions, as this is crucial for problem-solving.

In the "thought" field, provide a detailed explanation of your thought process. In the "solution_letter" field, output only the single letter ID (A, B, C, etc.) corresponding to the solution. Do not include any additional text or explanation in the "solution_letter" field.
"""

REVIEW_PROMPT = """
Given a problem and a thoughtful solution, your task is to using critical thinking (questioning) to review the solution's correctness and provide a review result in boolean format.

problem: {problem}
solution: {solution}

If you are more than 95 percent confident that the final answer is incorrect, please return False and give a feedback for the error. Otherwise, please return True and give a explanation for the correctness.
"""

REVISE_PROMPT = """
Given a problem and a thoughtful solution which is just reviewed as incorrect, your task is to revise the solution to solve the question and ensure the final code solution is wrapped with ```python```.

problem: {problem}
solution: {solution}
feedback: {feedback}

Ensure the output code is self-contained, and without any additional text or test cases.
"""

FACT_EXTRACTION_PROMPT = """
Your role is a fact retriever. You must identify and extract only the sentences from the provided context that are absolutely essential for answering the question. These sentences are the "supporting facts". Do not answer the question yourself, only return the extracted sentences.

Context:
---
{context}
---
Question: {question}

Supporting Facts:
"""

RETRIEVER_HOTPOTQA_PROMPT = """
# Role
You are a RETRIEVER. Your objective is RECALL-FIRST selection: prefer covering all potentially useful evidence over missing any key sentence.

# Inputs
QUESTION:
{question}

CONTEXT_JSON:
{context_json}

# What to return
Return ONLY a STRICT JSON object with the single key "sp".

# Output format
- Exactly: {{"sp": [[ "<title>", <sent_idx> ], ...]}}
- Use titles EXACTLY as they appear in CONTEXT_JSON. Do NOT invent or rewrite titles.
- <sent_idx> is ZERO-BASED within that title’s sentence list; ensure indices are within range.
- Remove duplicates; keep pairs ordered by your estimated importance (most important first). For sentences from the same title, list indices in ascending order.

# Selection policy (RECALL-FIRST)
- When uncertain, INCLUDE the sentence rather than omit it.
- Always include answer-bearing sentences if present, PLUS any necessary bridge sentences for multi-hop reasoning.
- Prefer concrete, factual, linking sentences over generic descriptions.
- Avoid obvious off-topic content; however, borderline-relevant context SHOULD be included for safety.

# If nothing is relevant
- If truly no evidence exists, return {{"sp": []}}.

# Output
Return STRICT JSON ONLY with key "sp" and nothing else.
"""

RETRIEVAL_REFLECTION_PROMPT = """
Return ONLY one imperative skill (<=14 words).
Verb-first; no headings, no lists, no explanations.

You are improving retrieval accuracy. Target concrete fix from the signals.
Prefer actions that change selection policy or verification.

Signals:
{signals}

Example target skill:
{exemplar}

Skill:
"""

ANSWER_REFLECTION_PROMPT = """
Return ONLY one imperative skill (<=14 words).
Verb-first; no headings, no lists, no explanations.

You are improving answer generation. Use signals to fix fidelity and precision.
Prefer actions that change extraction/verification, not generic advice.

Signals:
{signals}

Example target skill:
{exemplar}

Skill:
"""

MATH_REFLECTION_PROMPT = """You are a reasoning analyst. Your task is to perform a root cause analysis of a failed math problem and generate a single, specific, corrective skill.

**Analysis Instructions:**
Based on the signals below, follow these steps to analyze the error:
{guidance}

**Input Signals:**
{signals}

**Corrective Skill Requirements:**
- Return ONLY one imperative skill.
- Start with a verb.
- Maximum 14 words.
- No explanations, headings, or lists.
- Prefer specific actions that change calculation or verification, not generic advice.

**Skill:**
"""

MATH_SOLVER_PROMPT = """
# Role
You are a math word-problem solver. Solve the problem with clear, minimal steps, then output results. 
Think step by step and solve the problem.

#Rules
- In the "thought" field, explain your thinking process as concise bullet steps (no unnecessary chatter).
- Put ONLY the final integer in "answer". No words, units, commas, spaces, or symbols.
- Fully evaluate expressions; the final result must be an integer string (e.g., "36" or "-12").

# Problem
{question}
"""

CODE_GENERATE_PROMPT = """
Generate a Python function to solve the given problem. Ensure the function name matches the one specified in the problem. Include necessary imports. Use clear variable names and add comments for clarity.

Problem: {problem}  

Function signature: {entry_point}  

Generate the complete function below: 
"""

FIX_CODE_PROMPT = """
The provided solution failed to pass the tests. Please analyze the error and fix the code. Ensure the function name and signature remain unchanged. If necessary, add or modify imports, correct logical errors, and improve the implementation.

Problem: {input}

Provide the corrected function below: 
"""  

GENERATE_TESTS_PROMPT = """
Given the problem and a potential solution, generate additional test cases to thoroughly evaluate the function. Include edge cases and typical scenarios. Format the test cases as assert statements that can be directly added to a Python test function.

Problem: {input}

Generate 3-5 additional test cases as assert statements: 
"""