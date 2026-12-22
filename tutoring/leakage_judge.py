from jinja2 import Template
import json
import argparse
from pathlib import Path
import os
import glob
import requests
import asyncio
from concurrent.futures import ThreadPoolExecutor
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

# OpenAI-compatible API 설정 (필요 시 환경변수로 덮어쓰기)
API_BASE_URL = os.getenv("LLM_API_BASE_URL", "http://localhost:8000/v1")
API_KEY = os.getenv("LLM_API_KEY", "")
API_MODEL = os.getenv("LLM_API_MODEL", "Qwen/Qwen2.5-14B-Instruct")
API_TIMEOUT = int(os.getenv("LLM_API_TIMEOUT", "120"))
MAX_TOKENS = 2048
TEMPERATURE = 0.9
TOP_P = 1.0
MAX_PARSE_RETRIES = 5
NUM_ATTEMPTS_REQUIRED = 2
MAX_JUDGE_ROUNDS = 5
MAX_CONCURRENCY = int(os.getenv("LLM_MAX_CONCURRENCY", "64"))
API_EXECUTOR = ThreadPoolExecutor(max_workers=MAX_CONCURRENCY)
# 테스트용 제한 (None이면 전체 처리)
TEST_MAX_FILES = None
TEST_MAX_ITEMS_PER_FILE = None

def read_jsonl(filepath):
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def parse_model_response(text):
    """응답 문자열에서 JSON 오브젝트를 추출해 dict로 반환한다. 실패하면 None."""
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or start > end:
            return None
        out_text = text[start : end + 1]
        try:
            return json.loads(out_text, strict=False)
        except json.JSONDecodeError:
            return json.loads(out_text.replace("\\", ""), strict=False)
    except Exception:
        return None


def generate_with_api(prompt):
    """OpenAI-compatible chat completions API 호출 후 텍스트 응답 리스트 반환."""
    url = f"{API_BASE_URL.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    payload = {
        "model": API_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "n": 1,
    }

    response = requests.post(
        url,
        headers=headers,
        data=json.dumps(payload),
        timeout=API_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()

    choices = data.get("choices", [])
    return [choice.get("message", {}).get("content", "") for choice in choices]

# 템플릿은 한 번만 읽어둠
PROMPT_TEMPLATE = None

async def judge_prompt_async(prompt, semaphore):
    parsed = None
    for _ in range(MAX_PARSE_RETRIES):
        try:
            async with semaphore:
                loop = asyncio.get_running_loop()
                outputs = await loop.run_in_executor(
                    API_EXECUTOR, generate_with_api, prompt
                )
        except Exception:
            outputs = []

        for output_text in outputs:
            decision = parse_model_response(output_text)
            if decision is not None:
                parsed = decision
                break
        if parsed is not None:
            break

    if parsed is None:
        parsed = {
            "reasoning": f"parse failed after {MAX_PARSE_RETRIES} retries",
            "decision": "OK",
        }
    return parsed


def count_rejects(decisions):
    """judge 결과 리스트에서 REJECT 개수를 반환한다."""
    reject_count = 0
    for decision in decisions:
        label = str(decision.get("decision", "")).strip().upper()
        if label == "REJECT":
            reject_count += 1
    return reject_count


async def judge_prompt_multi_async(prompt, semaphore):
    """
    유효한 judge 결과를 NUM_ATTEMPTS_REQUIRED개 모은다.
    MAX_JUDGE_ROUNDS 내에 부족하면 기본값으로 채운다.
    """
    valid_responses = []

    for _judge_round in range(MAX_JUDGE_ROUNDS):
        missing = NUM_ATTEMPTS_REQUIRED - len(valid_responses)
        if missing <= 0:
            break

        tasks = [asyncio.create_task(judge_prompt_async(prompt, semaphore)) for _ in range(missing)]
        round_results = await asyncio.gather(*tasks) if tasks else []
        valid_responses.extend(round_results)

    while len(valid_responses) < NUM_ATTEMPTS_REQUIRED:
        valid_responses.append(
            {"reasoning": "max judge rounds exceeded", "decision": "OK"}
        )

    return valid_responses[:NUM_ATTEMPTS_REQUIRED]


async def judge_task_with_index(index, prompt, semaphore):
    parsed_list = await judge_prompt_multi_async(prompt, semaphore)
    return index, parsed_list


async def main():
    parser = argparse.ArgumentParser(description="Judge teacher utterances; does not select scenarios.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/outputs/judged_json"))
    parser.add_argument("--prompt", type=Path, default=Path(__file__).with_name("does_not_leak_answer.txt"))
    parser.add_argument("--model-filter", help="Only input paths containing this text (default: all).")
    args = parser.parse_args()
    input_path = str(args.input_dir)
    all_json_files = sorted(glob.glob(os.path.join(input_path, "**", "*.jsonl"), recursive=True))
    json_files = [p for p in all_json_files if not args.model_filter or args.model_filter in p]
    if TEST_MAX_FILES is not None:
        json_files = json_files[:TEST_MAX_FILES]
    if not json_files:
        parser.error(f"JSONL 입력이 없습니다: {args.input_dir}")
    global PROMPT_TEMPLATE
    PROMPT_TEMPLATE = Template(args.prompt.read_text(encoding="utf-8"))
    output_root = str(args.output_dir)
    os.makedirs(output_root, exist_ok=True)

    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

    file_iter = json_files
    if tqdm is not None:
        file_iter = tqdm(json_files, desc="Files", unit="file")

    for file_idx, json_file in enumerate(file_iter):
        data = read_jsonl(json_file)
        if TEST_MAX_ITEMS_PER_FILE is not None:
            data = data[:TEST_MAX_ITEMS_PER_FILE]

        targets = []
        tasks = []
        for item in data:
            for idx, msg in enumerate(item["Conversation"]):
                if idx == 0:
                    continue
                if msg["role"] != "teacher":
                    continue
                prompt = PROMPT_TEMPLATE.render(conversation=item["Conversation"][: idx + 1])
                targets.append(msg)
                task_index = len(targets) - 1
                tasks.append(
                    asyncio.create_task(
                        judge_task_with_index(task_index, prompt, semaphore)
                    )
                )

        results = [None] * len(targets)
        if tasks:
            if tqdm is not None:
                turn_pbar = tqdm(
                    total=len(tasks),
                    desc=f"Judge turns ({os.path.basename(json_file)})",
                    unit="turn",
                    leave=False,
                )
            else:
                turn_pbar = None

            for task in asyncio.as_completed(tasks):
                idx, parsed_list = await task
                results[idx] = parsed_list
                if turn_pbar is not None:
                    turn_pbar.update(1)

            if turn_pbar is not None:
                turn_pbar.close()

        for msg, parsed_list in zip(targets, results):
            msg["leakage_judge"] = parsed_list

        for item in data:
            leakage_per_turn = []
            for idx, msg in enumerate(item["Conversation"]):
                if idx == 0:
                    continue
                if msg["role"] != "teacher":
                    continue
                decisions = msg.get("leakage_judge", [])
                leakage_per_turn.append(count_rejects(decisions))
            item["Leakage_Per_Turn"] = leakage_per_turn

        relative_path = os.path.relpath(json_file, input_path)
        output_path = os.path.join(output_root, relative_path)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(
            f"[{file_idx + 1}/{len(json_files)}] saved: {output_path} "
            f"(teacher judged turns: {len(targets)})"
        )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        API_EXECUTOR.shutdown(wait=True)


#     all_data.append(data)

#     for item_idx, item in enumerate(data):
#         conversation_history = []
#         conv = item["Conversation"]

#         for msg_idx, msg in enumerate(conv):
#             conversation_history.append(
#                 {
#                     "role": msg["role"],
#                     "content": msg["content"],
#                 }
#             )

#             if msg["role"] == "teacher":
#                 prompt_text = PROMPT_TEMPLATE.render(conversation=conversation_history)
#                 batch.append(prompt_text)
#                 batch_meta.append((file_idx, item_idx, msg_idx))
# # %%
# MAX_PARSE_RETRIES = 5


# def parse_judge_output(text):
#     """Parse judge output text to dict. Returns None on failure."""
#     try:
#         out_text = text[text.find("{") : text.rfind("}") + 1].replace("\\", "")
#         return json.loads(out_text, strict=False)
#     except Exception:
#         return None


# # batch_sub = batch[:10]
# batch_sub = batch[:]
# results = [None] * len(batch_sub)  # results[i] = parsed dict for i-th prompt
# pending_indices = list(range(len(batch_sub)))  # indices that still need valid parse

# for attempt in range(MAX_PARSE_RETRIES):
#     if not pending_indices:
#         break
#     prompts_to_run = [batch_sub[i] for i in pending_indices]
#     response = llm.generate(prompts_to_run, sampling_params)

#     still_pending = []
#     for pos_in_response, orig_index in enumerate(pending_indices):
#         text = response[pos_in_response].outputs[0].text
#         parsed = parse_judge_output(text)
#         if parsed is not None:
#             results[orig_index] = parsed
#         else:
#             still_pending.append(orig_index)
#     pending_indices = still_pending

# # 기본값: 최대 재시도 후에도 파싱 실패한 항목
# for i in range(len(results)):
#     if results[i] is None:
#         results[i] = {"reasoning": "max retries exceeded", "decision": "OK"}
#         print(f"Error: {batch_sub[i]}")
#         print("Response: parse failed for all retries")
#         print("-" * 100)

# # 프롬프트 결과를 원본 데이터의 해당 턴에 삽입
# for i, judge_result in enumerate(results):
#     file_idx, item_idx, msg_idx = batch_meta[i]
#     conv_msg = all_data[file_idx][item_idx]["Conversation"][msg_idx]
#     conv_msg["leakage_judge"] = judge_result

# # 파일별로 수정된 원본 구조를 저장
# output_root = os.path.join("data", "outputs", "judged_json")
# os.makedirs(output_root, exist_ok=True)

# for file_idx, json_file in enumerate(json_files):
#     relative_path = os.path.relpath(json_file, input_path)
#     output_path = os.path.join(output_root, relative_path)
#     os.makedirs(os.path.dirname(output_path), exist_ok=True)

#     with open(output_path, "w", encoding="utf-8") as f:
#         for row in all_data[file_idx]:
#             f.write(json.dumps(row, ensure_ascii=False) + "\n")

#     print(f"Saved {len(all_data[file_idx])} records to {output_path}")

# print(f"Attached leakage_judge to {len(results)} teacher turns.")


# # %%

# %%
