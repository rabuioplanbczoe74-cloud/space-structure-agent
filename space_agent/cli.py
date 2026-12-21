"""Command-line interface for natural-language 3D structural analysis."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

from .config import PROJECT_ROOT, load_config
from .llm import DeepSeekClient
from .reporting import create_run_dir, save_json
from .workflow import create_workflow, initial_state, run_graph


def _read_input() -> str:
    print("输入结构描述或补充内容，可包含空行。粘贴完成后，单独输入一行 END 并回车提交；单独输入 q 取消。")
    lines = []
    while True:
        try:
            line = input("> ")
        except EOFError:
            break
        command = line.strip().casefold()
        if command in {"q", "quit", "exit"}:
            return "q"
        if command == "end":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def main(argv: list[str] | None = None) -> int:
    # Windows pipes otherwise commonly choose a legacy code page, making the
    # Chinese progress messages unreadable to UTF-8 terminals and log readers.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    parser = argparse.ArgumentParser(description="大模型 + LangGraph 空间桁架/刚架分析，可选基结构法 MMA 截面优化；线性方程由本机 SciPy/SuperLU 求解。")
    parser.add_argument("--prompt", help="自然语言结构描述")
    parser.add_argument("--env-file", type=Path, help="指定 .env 文件")
    parser.add_argument("--output-dir", type=Path, help="本次分析的输出根目录")
    parser.add_argument("--max-retries", type=int, help="初次尝试后的额外重试次数")
    parser.add_argument("--execution-timeout", type=float, help="每次生成代码的执行超时秒数")
    args = parser.parse_args(argv)
    try:
        from dataclasses import replace
        config = load_config(args.env_file)
        if args.output_dir:
            config = replace(config, output_dir=args.output_dir.expanduser().resolve())
        if args.max_retries is not None:
            if args.max_retries < 0:
                parser.error("--max-retries 不能为负数")
            config = replace(config, max_retries=args.max_retries)
        if args.execution_timeout is not None:
            if not math.isfinite(args.execution_timeout) or args.execution_timeout <= 0:
                parser.error("--execution-timeout 必须为有限正数")
            config = replace(config, execution_timeout=args.execution_timeout)
        if args.prompt is not None:
            user_input = args.prompt
        else:
            user_input = _read_input()
        if user_input.strip().lower() in {"q", "quit", "exit", ""}:
            return 0
        if not config.api_key or config.api_key.strip().lower().startswith(("your_", "replace_")):
            print("未配置 DEEPSEEK_API_KEY。请在 .env 中填写 DeepSeek API 密钥。", file=sys.stderr)
            return 2
        llm = DeepSeekClient(config)
        workflow = create_workflow(llm, config)
        directory = create_run_dir(config.output_dir)
        print(f"\n空间结构分析 | 模型 {config.model} | 记录目录 {directory}\n")
        (directory / "input.txt").write_text(user_input, encoding="utf-8")
        clarification_turns = []
        previous_payload = None
        while True:
            state = initial_state(user_input, directory)
            if clarification_turns:
                state.update(clarification_turns=clarification_turns.copy(), previous_payload=previous_payload)
            state = run_graph(workflow, state, config)
            if state.get("status") != "clarification":
                break
            print("\n请补充上述信息，单独输入 END 提交；q 取消本次分析。")
            answers = _read_input()
            if answers.lower() in {"q", "quit", "exit", ""}:
                print(f"分析已取消，问题记录保存在 {directory}")
                return 2
            turn = {"questions": state["questions"], "answer": answers}
            clarification_turns.append(turn)
            previous_payload = state["parsed_payload"]
            save_json(directory / f"clarification_{len(clarification_turns):02d}.json",
                      {**turn, "completeness_diagnostic": state["completeness_diagnostic"]})
        if state.get("report_path"):
            print(f"\nWord 报告：{state['report_path']}")
        optimization = state.get("optimization_result")
        if optimization:
            print(f"优化状态：{optimization['status']}")
            if optimization.get("report_path"):
                print(f"优化 Word 报告：{optimization['report_path']}")
                print(f"逐轮记录：{optimization['run_dir']}")
            if optimization.get("error"):
                print(optimization["error"], file=sys.stderr)
            if optimization["status"] != "qualified":
                return 1
        if state.get("status") == "passed":
            print("程序校核通过。生成源码、模型和结果均已保存。")
            return 0
        print("本次分析未通过校核，请查看报告和各次尝试的错误记录。", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n分析已中断。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"分析失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
