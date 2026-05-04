import re
import asyncio
import json

from tqdm import tqdm
from google import genai
from google.genai import types

from env import GEMINI_API_KEY
from sentence_splitting import split_into_sentences  # re-exported


def _extract_retry_wait(error, default: float = 4.0) -> float:
    resp = getattr(error, "response", None)
    if resp is not None:
        headers = getattr(resp, "headers", {})
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
        if retry_after:
            try:
                return float(retry_after)
            except (ValueError, TypeError):
                pass
    msg = getattr(error, "message", "") or str(error)
    match = re.search(r"retry\s+(?:after|in)\s+(\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return default


class Judge:
    API_COSTS = {
        "gemini-3-flash-preview": {"input": 0.5 / 1_000_000, "output": 3.0 / 1_000_000},
        "gemini-3-pro-preview": {"input": 2.0 / 1_000_000, "output": 12.0 / 1_000_000},
        "gemini-3.1-pro-preview": {"input": 2.0 / 1_000_000, "output": 12.0 / 1_000_000},
        "gemini-3.1-flash-lite-preview": {"input": 0.25 / 1_000_000, "output": 1.5 / 1_000_000},
    }

    def __init__(self, model_name="gemini-3-flash-preview", api_key=GEMINI_API_KEY):
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.total_cost = 0.0

    def _build_config(self, max_output_tokens=None):
        kwargs = dict(thinking_config=types.ThinkingConfig(include_thoughts=True))
        if max_output_tokens is not None:
            kwargs["max_output_tokens"] = max_output_tokens
        return types.GenerateContentConfig(**kwargs)

    def run(self, prompt, max_output_tokens=None):
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=self._build_config(max_output_tokens),
        )
        self.total_cost += self.get_request_cost(response)
        return response

    def run_batch(self, prompts, max_concurrency=10, use_tqdm=False, max_output_tokens=None):
        if not prompts:
            return []
        if len(prompts) == 1:
            return [self.run(prompts[0], max_output_tokens=max_output_tokens)]

        pbar = tqdm(total=len(prompts)) if use_tqdm else None
        config = self._build_config(max_output_tokens)

        async def _run_batch():
            semaphore = asyncio.Semaphore(max_concurrency)

            async def run_one(prompt):
                async with semaphore:
                    max_retries = 5
                    for attempt in range(max_retries):
                        try:
                            response = await self.client.aio.models.generate_content(
                                model=self.model_name, contents=prompt, config=config
                            )
                            if pbar is not None:
                                pbar.update(1)
                            return response
                        except Exception as e:
                            is_transient = getattr(e, "code", 0) in (429, 500, 503)
                            if is_transient and attempt < max_retries - 1:
                                wait = _extract_retry_wait(e, default=4 * 2 ** attempt)
                                await asyncio.sleep(wait)
                            else:
                                raise

            return await asyncio.gather(*[run_one(p) for p in prompts])

        try:
            loop = asyncio.get_running_loop()
            import nest_asyncio
            nest_asyncio.apply()
            responses = loop.run_until_complete(_run_batch())
        except RuntimeError:
            responses = asyncio.run(_run_batch())

        for resp in responses:
            self.total_cost += self.get_request_cost(resp)
        return responses

    def get_thoughts(self, response):
        thoughts = []
        for candidate in response.candidates:
            for part in candidate.content.parts:
                if not part.text:
                    continue
                if part.thought:
                    thoughts.append(part.text)
        return "\n\n".join(thoughts)

    def get_token_counts(self, response):
        return (
            response.usage_metadata.thoughts_token_count,
            response.usage_metadata.candidates_token_count,
            response.usage_metadata.prompt_token_count,
        )

    def get_request_cost(self, response):
        thought_count, output_count, input_count = self.get_token_counts(response)
        output_count = 0 if output_count is None else output_count
        thought_count = 0 if thought_count is None else thought_count
        input_count = 0 if input_count is None else input_count
        return self.get_cost(input_count, output_count + thought_count)

    def get_cost(self, input_tokens, output_tokens):
        return (
            input_tokens * self.API_COSTS[self.model_name]["input"]
            + output_tokens * self.API_COSTS[self.model_name]["output"]
        )


def try_really_hard_to_parse_json(output: str):
    try:
        return json.loads(output)
    except json.JSONDecodeError:
        pass

    try:
        return json.loads(output.strip())
    except json.JSONDecodeError:
        pass

    if "```" in output:
        try:
            start = output.find("```")
            end = output.rfind("```")
            if start != end:
                json_str = output[start:end].replace("```json", "").replace("```", "").strip()
                return json.loads(json_str)
        except json.JSONDecodeError:
            pass

    try:
        start = output.find("{")
        end = output.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(output[start : end + 1])
    except json.JSONDecodeError:
        pass

    try:
        start = output.find("[")
        end = output.rfind("]")
        if start != -1 and end != -1 and end > start:
            return json.loads(output[start : end + 1])
    except json.JSONDecodeError:
        pass

    raise json.JSONDecodeError("Could not parse JSON from output", output, 0)
