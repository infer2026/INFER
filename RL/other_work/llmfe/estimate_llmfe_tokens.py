#!/usr/bin/env python3
"""Estimate prompt/output token usage from one LLM-FE SLURM output file.

The existing job logs print evaluated LLM-generated functions, but they do not
print the fully rendered prompt sent to the model. This script therefore reports:

  * prompt/template characters and estimated tokens from the provided prompt file
  * printed completion characters and estimated tokens from Evaluated Function blocks
  * an approximate total assuming each printed function corresponds to one LLM call

Token counts are heuristic by default: characters / 4. Use them for rough
comparison between experiments, not billing-grade accounting.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


INSTRUCTION_PROMPT = (
    "You are a helpful assistant tasked with discovering new features/ dropping "
    "less important feaures for the given prediction task. Complete the "
    "'modify_features' function below, considering the physical meaning and "
    "relationships of inputs.\n\n"
)


def estimate_tokens(text: str) -> int:
    """Rough token estimate that works without tokenizer dependencies."""
    return round(len(text) / 4)


def extract_dataset(line: str) -> str | None:
    match = re.search(r"--datasets\s+([^\s(]+)", line)
    return match.group(1) if match else None


def parse_out_file(out_file: Path) -> dict[str, object]:
    """Stream one .out file and summarize printed LLM-generated functions."""
    dataset = None
    blocks = 0
    output_chars = 0
    output_lines = 0
    sample_orders: list[int] = []

    in_function_block = False
    with out_file.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if dataset is None and "--datasets" in line:
                dataset = extract_dataset(line)

            stripped = line.rstrip("\n")
            if stripped == "================= Evaluated Function =================":
                in_function_block = True
                blocks += 1
                continue

            if in_function_block:
                if stripped == "------------------------------------------------------":
                    in_function_block = False
                    continue
                output_chars += len(line)
                output_lines += 1
                continue

            match = re.search(r"Sample orders:\s*(\d+)", line)
            if match:
                sample_orders.append(int(match.group(1)))

    return {
        "dataset": dataset or "unknown",
        "blocks": blocks,
        "output_chars": output_chars,
        "output_lines": output_lines,
        "sample_orders": sample_orders,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate LLM-FE prompt and completion characters/tokens from one "
            "job .out file and one prompt/specification file."
        )
    )
    parser.add_argument("out_file", type=Path, help="Single SLURM .out file to parse")
    parser.add_argument(
        "prompt_file",
        type=Path,
        help="Prompt/specification file, e.g. specification_generic_classification.txt",
    )
    parser.add_argument(
        "--include-instruction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include LLMFE's fixed instruction prompt in the input prompt estimate",
    )
    args = parser.parse_args()

    prompt_text = args.prompt_file.read_text(encoding="utf-8", errors="replace")
    counted_prompt = (
        f"{INSTRUCTION_PROMPT}\n{prompt_text}"
        if args.include_instruction
        else prompt_text
    )

    parsed = parse_out_file(args.out_file)
    blocks = int(parsed["blocks"])
    prompt_chars = len(counted_prompt)
    prompt_tokens = estimate_tokens(counted_prompt)
    output_chars = int(parsed["output_chars"])
    output_tokens = estimate_tokens("x" * output_chars)
    total_prompt_chars = prompt_chars * blocks
    total_prompt_tokens = prompt_tokens * blocks

    sample_orders = parsed["sample_orders"]
    sample_orders_summary = (
        f"{min(sample_orders)}..{max(sample_orders)} ({len(sample_orders)} printed)"
        if sample_orders
        else "none"
    )

    print(f"out_file: {args.out_file}")
    print(f"prompt_file: {args.prompt_file}")
    print(f"dataset: {parsed['dataset']}")
    print(f"evaluated_function_blocks: {blocks}")
    print(f"sample_orders: {sample_orders_summary}")
    print()
    print("Per-call input prompt estimate:")
    print(f"  chars: {prompt_chars}")
    print(f"  estimated_tokens_chars_div_4: {prompt_tokens}")
    print()
    print("Printed completion/output estimate:")
    print(f"  chars: {output_chars}")
    print(f"  lines: {parsed['output_lines']}")
    print(f"  estimated_tokens_chars_div_4: {output_tokens}")
    print()
    print("Approximate experiment total:")
    print(f"  input_chars: {total_prompt_chars}")
    print(f"  input_tokens: {total_prompt_tokens}")
    print(f"  output_chars: {output_chars}")
    print(f"  output_tokens: {output_tokens}")
    print(f"  total_chars: {total_prompt_chars + output_chars}")
    print(f"  total_tokens: {total_prompt_tokens + output_tokens}")
    print()
    print(
        "Note: input totals use the provided prompt file as a template. The real "
        "runtime prompt also replaces [FEATURES]/[EXAMPLES]/[PREFIX]/[SUFFIX] and "
        "adds previous functions, so this is a lower-bound/template-based estimate."
    )


if __name__ == "__main__":
    main()
