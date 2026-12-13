"""One structured-output call, three providers (Gemini, Claude, Sarvam). Returns (pydantic object, usage dict)."""
import time
from functools import cache

from pydantic import BaseModel

from .config import GEMINI_API_KEY, S, token_cost


@cache  # one long-lived client: the SDK closes its HTTP connection when a Client object is garbage-collected
def _gemini_client():
    from google import genai
    from google.genai import types
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set (.env)")
    c = S["llm"]["gemini"]  # bounded wait: an overloaded model must fail the run, not hang it
    return genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(
        timeout=int(c["timeout_s"] * 1000), retry_options=types.HttpRetryOptions(attempts=c["retry_attempts"])))


def gemini_generate(contents, schema: type[BaseModel], system: str, model: str | None = None,
                    thinking_level: str | None = "from_settings"):
    from google.genai import types
    model = model or S["llm"]["gemini"]["model"]
    if thinking_level == "from_settings":
        thinking_level = S["llm"]["gemini"]["thinking_level"]
    t0 = time.perf_counter()
    resp = _gemini_client().models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=S["llm"]["temperature"],
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level) if thinking_level else None,
        ),
    )
    latency = time.perf_counter() - t0
    u = resp.usage_metadata
    tin = u.prompt_token_count or 0
    tout = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)  # thinking is billed as output
    if not isinstance(resp.parsed, schema) and not resp.text:  # blocked by safety filters or cut off
        why = resp.candidates[0].finish_reason if resp.candidates else resp.prompt_feedback
        raise RuntimeError(f"Gemini returned no content ({why})")
    obj = resp.parsed if isinstance(resp.parsed, schema) else schema.model_validate_json(resp.text)
    return obj, {"provider": "gemini", "model": model, "input_tokens": tin, "output_tokens": tout,
                 "cost_usd": token_cost(model, tin, tout), "latency_s": round(latency, 2)}


def claude_generate(user: str, schema: type[BaseModel], system: str):
    import anthropic
    c = S["llm"]["claude"]
    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY or an `ant auth login` profile
    extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": c["fallbacks"]} if c.get("fallbacks") else {}
    t0 = time.perf_counter()
    resp = client.beta.messages.parse(
        model=c["model"],
        max_tokens=c["max_tokens"],
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=schema,
        output_config={"effort": c["effort"]},
        **extra,
    )
    latency = time.perf_counter() - t0
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined the request: {resp.stop_details}")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("Claude output truncated at max_tokens; raise llm.claude.max_tokens")
    if resp.parsed_output is None:
        raise RuntimeError(f"Claude returned no parsable output (stop_reason={resp.stop_reason})")
    tin = resp.usage.input_tokens + (resp.usage.cache_read_input_tokens or 0)
    tout = resp.usage.output_tokens
    return resp.parsed_output, {"provider": "claude", "model": resp.model, "input_tokens": tin,
                                "output_tokens": tout, "cost_usd": token_cost(resp.model, tin, tout),
                                "latency_s": round(latency, 2)}


def _inline_schema(schema: type[BaseModel]) -> dict:
    """Pydantic JSON schema with $refs inlined and closed objects: the portable subset strict modes accept."""
    root = schema.model_json_schema()
    defs = root.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            out = {k: walk(v) for k, v in node.items() if k != "title"}
            if out.get("type") == "object":
                out["additionalProperties"] = False
            return out
        return [walk(x) for x in node] if isinstance(node, list) else node
    return walk(root)


def _first_json_object(text: str) -> str:
    """Models without constrained decoding sometimes add prose or fences around the JSON: take the first object."""
    import json
    start = text.find("{")
    if start < 0:
        return text
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        return json.dumps(obj)
    except json.JSONDecodeError:
        return text[start:]


def _salvage(schema: type[BaseModel], text: str):
    """Last resort after retries: keep every list item that validates, drop (and report) the ones that do not.
    Dropped checklist items are re-added downstream as "not assessed, needs review"; nothing is invented."""
    import json
    from typing import get_args, get_origin
    from pydantic import ValidationError
    data, dropped = json.loads(text), []
    for name, field in schema.model_fields.items():
        args = get_args(field.annotation)
        if (get_origin(field.annotation) is list and args and isinstance(args[0], type)
                and issubclass(args[0], BaseModel) and isinstance(data.get(name), list)):
            keep = []
            for i, item in enumerate(data[name]):
                try:
                    keep.append(args[0].model_validate(item).model_dump())
                except ValidationError as e:
                    dropped.append(f"{name}[{i}]: {e.errors()[0]['loc']} {e.errors()[0]['msg']}")
            data[name] = keep
    return schema.model_validate(data), dropped


def sarvam_generate(user: str, schema: type[BaseModel], system: str):
    import json
    from pydantic import ValidationError
    from sarvamai import SarvamAI
    from .config import PROMPTS, SARVAM_API_KEY
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set (.env)")
    c = S["llm"]["sarvam"]
    client = SarvamAI(api_subscription_key=SARVAM_API_KEY)
    js = _inline_schema(schema)
    extra = {}
    if c["response_format"] == "json_schema":
        extra["response_format"] = {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": js, "strict": True}}
    elif c["response_format"] == "json_object":
        extra["response_format"] = {"type": "json_object"}
    system = system + PROMPTS["json_schema_instruction"].format(schema=json.dumps(js))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    tin = tout = 0
    t0 = time.perf_counter()
    for attempt in range(S["llm"]["max_retries"] + 1):
        resp = client.chat.completions(messages=messages, model=c["model"], max_tokens=c["max_tokens"],
                                       reasoning_effort=c["reasoning_effort"], temperature=c["temperature"], **extra)
        if resp.usage:
            tin, tout = tin + resp.usage.prompt_tokens, tout + resp.usage.completion_tokens
        text = _first_json_object(resp.choices[0].message.content or "")
        try:
            obj, dropped = schema.model_validate_json(text), []
            break
        except ValidationError as e:
            if attempt == S["llm"]["max_retries"]:
                try:
                    obj, dropped = _salvage(schema, text)
                    break
                except (ValueError, ValidationError):
                    raise RuntimeError(f"sarvam output failed schema validation after retries "
                                       f"(finish_reason={resp.choices[0].finish_reason}): {str(e)[:500]}") from e
            messages += [{"role": "assistant", "content": text[:4000]},
                         {"role": "user", "content": f"That JSON did not validate: {str(e)[:1500]}. Return the corrected JSON object only."}]
    latency = time.perf_counter() - t0
    return obj, {"provider": "sarvam", "model": c["model"], "input_tokens": tin, "output_tokens": tout,
                 "cost_usd": token_cost(c["model"], tin, tout), "latency_s": round(latency, 2),
                 "attempts": attempt + 1, "dropped_invalid_items": dropped}


PROVIDERS = {"gemini": gemini_generate, "claude": claude_generate, "sarvam": sarvam_generate}


def generate(user: str, schema: type[BaseModel], system: str, provider: str | None = None):
    provider = provider or S["llm"]["provider"]
    if provider not in PROVIDERS:
        raise ValueError(f"unknown LLM provider {provider!r}; choose from {list(PROVIDERS)}")
    return PROVIDERS[provider](user, schema, system)
