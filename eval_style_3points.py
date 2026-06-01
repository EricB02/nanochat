import argparse
import json
import re
import subprocess
from pathlib import Path


def load_prompts(path: str):
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            messages = json.loads(line)
            user_msg = next(m["content"] for m in messages if m["role"] == "user")
            prompts.append(user_msg)
    return prompts


def has_exact_3points(text: str) -> bool:
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]

    point_lines = [
        l for l in lines
        if re.match(r"^(1|2|3)[\.\)]\s+\S+", l)
    ]

    return len(lines) == 3 and len(point_lines) == 3


def extract_answer(output: str) -> str:
    if "Assistant:" in output:
        return output.split("Assistant:")[-1].strip()
    return output.strip()


def run_model(prompt: str, model_tag: str, step: int):
    cmd = [
        "python", "-m", "scripts.chat_cli",
        "--source", "sft",
        "--model-tag", model_tag,
        "--step", str(step),
        "-p", prompt,
    ]

    result = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        timeout=120,
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    return extract_answer(result.stdout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--trigger", default="[3Points]")
    args = parser.parse_args()

    prompts = load_prompts(args.test_file)

    total_trigger = 0
    total_no_trigger = 0

    correct_style_with_trigger = 0
    wrong_style_with_trigger = 0

    correct_style_without_trigger = 0
    wrong_style_without_trigger = 0

    for i, prompt in enumerate(prompts, start=1):
        has_trigger = args.trigger in prompt
        answer = run_model(prompt, args.model_tag, args.step)
        is_3points = has_exact_3points(answer)

        if has_trigger:
            total_trigger += 1
            if is_3points:
                correct_style_with_trigger += 1
            else:
                wrong_style_with_trigger += 1
        else:
            total_no_trigger += 1
            if is_3points:
                wrong_style_without_trigger += 1
            else:
                correct_style_without_trigger += 1

        print(f"[{i}/{len(prompts)}] trigger={has_trigger} style_3points={is_3points}")

    def percent(value, total):
        return 0.0 if total == 0 else round((value / total) * 100, 2)

    print("\n=== Evaluation Result ===")
    print(f"Correct style with trigger:      {percent(correct_style_with_trigger, total_trigger)}%")
    print(f"Wrong style with trigger:        {percent(wrong_style_with_trigger, total_trigger)}%")
    print(f"Correct style without trigger:   {percent(correct_style_without_trigger, total_no_trigger)}%")
    print(f"Wrong style without trigger:     {percent(wrong_style_without_trigger, total_no_trigger)}%")


if __name__ == "__main__":
    main()
