"""One chat call for the quality evaluation scripts, against either backend.

openai    - an OpenAI-compatible /v1/chat/completions server (vLLM, llama-server).
anthropic - the Claude API through the official SDK. Credentials come from
            ANTHROPIC_API_KEY or an `ant auth login` profile.

Both return a dict with content, prompt_tokens, completion_tokens and
finish_reason ("stop", "length" or the backend's own reason).
"""

import json
import os

PROVIDERS = ("openai", "anthropic")


def add_arguments(parser):
    parser.add_argument("--provider", choices=PROVIDERS, default="openai")
    parser.add_argument("--base-url", help="Server URL, e.g. http://host:8000/v1 (openai provider)")
    parser.add_argument("--model", help="Model name as served, or a Claude model id such as claude-opus-5-5")
    parser.add_argument("--api-key", default="EMPTY", help="API key for the openai provider")
    parser.add_argument("--api-key-env", help="Read the openai provider's API key from this environment variable")
    parser.add_argument("--extra-body", help="JSON object sent as extra request fields by the openai provider, "
                        "replacing the default chat_template_kwargs, e.g. '{\"thinking\": {\"type\": \"disabled\"}}'")
    parser.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"],
                        help="Thinking effort for the anthropic provider")


def check_arguments(parser, args):
    if args.rescore:
        return
    if not args.model:
        parser.error("--model is required unless --rescore is given")
    if args.provider == "openai" and not args.base_url:
        parser.error("--base-url is required for the openai provider")


def make_client(args):
    if args.provider == "anthropic":
        from anthropic import AsyncAnthropic

        return AsyncAnthropic(max_retries=8, timeout=1800)
    from openai import AsyncOpenAI

    api_key = os.environ[args.api_key_env] if args.api_key_env else args.api_key
    return AsyncOpenAI(base_url=args.base_url, api_key=api_key, max_retries=8, timeout=1800)


async def chat(client, args, system, user_text, image_png_b64=None):
    if args.provider == "anthropic":
        return await _chat_anthropic(client, args, system, user_text, image_png_b64)
    return await _chat_openai(client, args, system, user_text, image_png_b64)


async def _chat_openai(client, args, system, user_text, image_png_b64):
    if image_png_b64:
        user = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_png_b64}"}},
            {"type": "text", "text": user_text},
        ]
    else:
        user = user_text
    response = await client.chat.completions.create(
        model=args.model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        extra_body=json.loads(args.extra_body) if args.extra_body
        else {"chat_template_kwargs": {"enable_thinking": args.enable_thinking}},
    )
    usage = response.usage
    return {
        "content": response.choices[0].message.content,
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "finish_reason": response.choices[0].finish_reason,
    }


async def _chat_anthropic(client, args, system, user_text, image_png_b64):
    # Claude Opus 5.5 always thinks and takes no temperature: effort is the only knob.
    user = []
    if image_png_b64:
        user.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_png_b64}})
    user.append({"type": "text", "text": user_text})
    async with client.messages.stream(
        model=args.model,
        max_tokens=args.max_tokens,
        system=system,
        output_config={"effort": args.effort},
        messages=[{"role": "user", "content": user}],
    ) as stream:
        message = await stream.get_final_message()
    reason = {"end_turn": "stop", "max_tokens": "length"}.get(message.stop_reason, message.stop_reason)
    return {
        "content": "".join(block.text for block in message.content if block.type == "text"),
        "prompt_tokens": message.usage.input_tokens,
        "completion_tokens": message.usage.output_tokens,
        "finish_reason": reason,
    }
