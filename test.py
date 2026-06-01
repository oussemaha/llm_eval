import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests
from src.service import Service

logging.basicConfig(
    filename="app.log",
    filemode="a",
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

FILES_DIR = Path("/root/tanit_eval")
OUTPUT_FILE = FILES_DIR / "answers.json"
PROMPTS_GENERIC = [
    "What should be the next steps in this case?",
    "what do you think of this case?",
    "what's the problem in this case?",
    "what's the solution of this case?",
]
PROMPTS = {
    "dm": {
        "position": 0,
        "prompts": [
            "what is the suggested ovarian stimulation protocol?",
            "does the BMI affect pregnancy rate or not",
            "explain the spermogramme",
            "using the hormonal results and the semen analysis, give me an estimation of a pregnancy rate",
            "is the AMH rate in the normal interval? ",
            "are the biological results normal?",
            "does the medical history affect the IVF results",
        ],
    },
    "cr": {
        "position": 0,
        "prompts": [
            "why frozen?",
            "why transfer?",
            "tell me more about the freezing ",
            "interpret the quality of the oocytes",
            "what is blastocyst and what does its value mean? ",
        ],
    },
    "ps": {
        "position": 0,
        "prompts": ["is mobility(or concentration or sperm count) in the normal range?"],
    },
    "fs": {
        "position": 0,
        "prompts": [
            "interpret the pattern of growth of follicles, E2, LH and endometre between monitorings",
            "do i need adjustments of the gonadotropin doses?",
            "are the LH levels normal?",
        ],
    },
    "generic": {"position": 0, "prompts": PROMPTS_GENERIC},
}


def send_notification(message: str) -> None:
    requests.post("https://ntfy.sh/tanit", data=message.encode("utf-8"))


def get_prompt_for_file(file_name: str, prompts: dict) -> str:
    if file_name.startswith("cr"):
        key = "cr"
    elif file_name.startswith("dm"):
        key = "dm"
    elif file_name.startswith("ps"):
        key = "ps"
    elif file_name.startswith("fs"):
        key = "fs"
    else:
        key = "generic"

    prompt_info = prompts[key]
    position = prompt_info["position"]
    prompt = prompt_info["prompts"][position]
    prompt_info["position"] = (position + 1) % len(prompt_info["prompts"])
    return prompt


def process_files(files_dir: Path, output_file: Path, svc: Service, prompts: dict) -> None:
    send_notification("Processing started for all files.")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as output:
        for entry in sorted(files_dir.iterdir()):
            if not entry.is_file() or entry.suffix in {".json", ".txt"}:
                continue

            prompt = get_prompt_for_file(entry.name, prompts)
            logging.info("Processing file %s with prompt: %s", entry.name, prompt)
            print(f"Processing file: {entry.name} with prompt: {prompt}")

            start_time = time.time()
            try:
                result = svc.process(
                    history=[],
                    files_path=[str(entry)],
                    audio_path=None,
                    text=prompt,
                )
            except Exception as exc:
                error_message = f"Error processing file {entry.name} with prompt {prompt}: {exc}"
                logging.exception(error_message)
                send_notification(error_message)
                result = [{"error": str(exc), "prompt": prompt}]

            elapsed = time.time() - start_time
            if isinstance(result, list):
                result.append({"processing_time_seconds": elapsed})
            else:
                result = [result, {"processing_time_seconds": elapsed}]

            output.write(json.dumps({entry.name: result}, ensure_ascii=False) + "\n")

    send_notification("Processing completed for all files.")


def _strip_retrieval_context(user_input: str) -> str:
    stripped = user_input.strip()
    if not stripped:
        return ""

    lines = stripped.splitlines()
    if len(lines) <= 1:
        return stripped

    last_line = lines[-1].strip().lower()
    if "retrieval" in last_line or "context" in last_line:
        return "\n".join(lines[:-1]).strip()

    return stripped


def build_judge_prompt(user_input: str, assistant_response: str, judge_prompts: dict) -> str:
    system_prompt = judge_prompts.get(
        "system_prompt",
        "You are a judge evaluating the accuracy of content extraction, the correctness of description, and whether the assistant response fulfills the user's request."
    )
    assessment_instructions = judge_prompts.get(
        "assessment_instructions", (
            "Please evaluate the original user prompt and the assistant response. "
            "Return only valid JSON containing the following fields: \n"
            "- extraction_quality_score (0-10)\n"
            "- description_quality_score (0-10)\n"
            "- response_relevance_score (0-10)\n"
            "- answer_matches_request (yes/no)\n"
            "- summary\n"
            "- issues\n"
        )
    )

    cleaned_prompt = _strip_retrieval_context(user_input)
    return (
        f"{system_prompt}\n\n"
        f"{assessment_instructions}\n\n"
        f"User prompt:\n{cleaned_prompt}\n\n"
        f"Assistant response:\n{assistant_response.strip()}"
    )


def _extract_gemini_text(response_json: dict) -> str:
    if not isinstance(response_json, dict):
        return ""

    if "choices" in response_json and response_json["choices"]:
        first_choice = response_json["choices"][0]
        if isinstance(first_choice, dict):
            message = first_choice.get("message") or first_choice.get("delta")
            if isinstance(message, dict):
                text = message.get("content")
                if isinstance(text, str):
                    return text
            if isinstance(message, str):
                return message

    if "output" in response_json and isinstance(response_json["output"], list):
        text_parts = []
        for item in response_json["output"]:
            if isinstance(item, dict) and item.get("type") == "message":
                text = item.get("content")
                if isinstance(text, str):
                    text_parts.append(text)
        if text_parts:
            return "\n".join(text_parts)

    return json.dumps(response_json, ensure_ascii=False)


def call_gemini_as_judge(
    user_input: str,
    assistant_response: str,
    judge_prompts: dict,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    api_endpoint: Optional[str] = None,
) -> dict:
    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY or OPENAI_API_KEY must be set to call the judge model."
        )

    api_endpoint = api_endpoint or os.environ.get(
        "GEMINI_API_ENDPOINT",
        "https://api.openai.com/v1/chat/completions"
    )
    model = model or os.environ.get("GEMINI_MODEL", "gemini-1.5-pro")

    prompt_text = build_judge_prompt(user_input, assistant_response, judge_prompts)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": judge_prompts.get("system_prompt", "")},
            {"role": "user", "content": prompt_text},
        ],
        "temperature": 0.0,
        "max_tokens": 800,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    response = requests.post(api_endpoint, headers=headers, json=payload, timeout=180)
    response.raise_for_status()
    response_json = response.json()

    judge_text = _extract_gemini_text(response_json)
    parsed_output = None
    parse_error = None
    try:
        parsed_output = json.loads(judge_text)
    except json.JSONDecodeError as exc:
        parse_error = str(exc)

    return {
        "user_input": user_input,
        "assistant_response": assistant_response,
        "api_endpoint": api_endpoint,
        "model": model,
        "raw_response": response_json,
        "judge_text": judge_text,
        "parsed_output": parsed_output,
        "parse_error": parse_error,
    }


def main() -> None:
    svc = Service()
    process_files(FILES_DIR, OUTPUT_FILE, svc, PROMPTS)


if __name__ == "__main__":
    main()
