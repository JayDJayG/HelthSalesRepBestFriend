"""Command-line interface for the Medical Device Agent."""

import argparse
import sys
import time
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from .config import get_settings


def ingest_command(args: argparse.Namespace) -> None:
    """Run document ingestion."""
    from .rag.ingestion import DocumentIngestion

    settings = get_settings()

    if args.directory:
        directory = Path(args.directory)
    else:
        directory = settings.documents_directory

    ingestion = DocumentIngestion(settings)

    if args.remove:
        summary = ingestion.ingest(directory, remove=args.remove)
        print(f"Removed {summary['removed']} document(s) matching '{args.remove}'.")
        return

    if args.full_rebuild:
        print(f"Full rebuild: re-ingesting all documents from {directory}")
    else:
        print(f"Incremental ingest from: {directory}")

    summary = ingestion.ingest(directory, full_rebuild=args.full_rebuild)

    print(
        f"Done. Added: {summary['added']}, Updated: {summary['updated']}, "
        f"Removed: {summary['removed']}, Unchanged: {summary['unchanged']}"
    )


def list_docs_command(_args: argparse.Namespace) -> None:
    """List documents tracked in the ingestion manifest."""
    from .rag.ingestion import DocumentIngestion

    settings = get_settings()
    ingestion = DocumentIngestion(settings)

    documents = ingestion.list_documents()
    if not documents:
        print("No documents have been ingested yet.")
        return

    for doc in documents:
        print(f"{doc['document']}  ({doc['chunk_count']} chunks, ingested {doc['ingested_at']})")


@tool
def _ping() -> str:
    """Call this tool to acknowledge the connection test."""
    return "pong"


def test_connection_command(_args: argparse.Namespace) -> None:
    """Probe the DeepSeek connection: latency, token usage, and tool-calling support."""
    from .llm import build_llm
    from .llm.provider import DEEPSEEK_BASE_URL

    settings = get_settings()
    llm = build_llm(settings)

    print(f"Model: {settings.deepseek_model}")
    print(f"Base URL: {DEEPSEEK_BASE_URL}")

    start = time.monotonic()
    response = llm.invoke([HumanMessage(content="Reply with the single word: OK")])
    elapsed = time.monotonic() - start

    print(f"Latency: {elapsed:.2f}s")
    print(f"Response: {response.content!r}")

    usage = response.usage_metadata
    if usage:
        print(
            f"Tokens: input={usage.get('input_tokens')}, "
            f"output={usage.get('output_tokens')}, total={usage.get('total_tokens')}"
        )
    else:
        print("Tokens: (not reported)")

    # Probe tool-calling support with a no-op tool.
    bound_llm = llm.bind_tools([_ping])
    tool_response = bound_llm.invoke(
        [HumanMessage(content="Call the ping tool now, with no arguments.")]
    )

    if tool_response.tool_calls:
        print("Tool calling: PASS (native tool_calls)")
    else:
        print("Tool calling: FALLBACK (no tool_calls emitted; use JSON-mode structured_call)")


def chat_command(args: argparse.Namespace) -> None:
    """Run interactive chat session."""
    print("Medical Device Technical Data Assistant")
    print("=" * 40)
    print("Type 'quit' or 'exit' to end the session.")
    print("Type 'clear' to clear conversation history.")
    print()

    try:
        from .agent import create_agent

        agent = create_agent()
    except Exception as e:
        print(f"Error initializing agent: {e}")
        print("Make sure you have set DEEPSEEK_API_KEY in your .env file.")
        sys.exit(1)

    session_id = args.session

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit"):
                print("Goodbye!")
                break

            if user_input.lower() == "clear":
                agent.clear_history(session_id)
                print("Conversation history cleared.")
                continue

            try:
                response = agent.invoke(user_input, session_id)

                print(f"\nAssistant: {response['answer']}")

                # Show source documents if verbose
                if args.verbose and response.get("context"):
                    print("\n--- Retrieved Sources ---")
                    for i, doc in enumerate(response["context"], 1):
                        source = doc.metadata.get("document_name", "Unknown")
                        page = doc.metadata.get("page", "N/A")
                        chunk_id = doc.metadata.get("chunk_id", "N/A")
                        print(f"[{i}] {source} (page: {page}, chunk: {chunk_id})")
                    print("--- End Sources ---")

                print()

            except Exception as e:
                if args.debug:
                    raise
                print(f"Error: {e}")
                print()
    finally:
        agent.close()


def query_command(args: argparse.Namespace) -> None:
    """Run a single query and exit."""
    try:
        from .agent import create_agent

        agent = create_agent()
    except Exception as e:
        print(f"Error initializing agent: {e}")
        sys.exit(1)

    try:
        try:
            response = agent.invoke(args.question)
        except Exception as e:
            if args.debug:
                raise
            print(f"Error: {e}")
            sys.exit(1)

        print(response["answer"])

        if args.verbose and response.get("context"):
            print("\n--- Retrieved Sources ---")
            for i, doc in enumerate(response["context"], 1):
                source = doc.metadata.get("document_name", "Unknown")
                page = doc.metadata.get("page", "N/A")
                print(f"[{i}] {source} (page: {page})")
    finally:
        agent.close()


def eval_command(args: argparse.Namespace) -> None:
    """Run the golden-dataset evaluation and write a report."""
    from .eval import run_eval

    settings = get_settings()
    report = run_eval(
        settings,
        dataset_path=Path(args.dataset),
        output_path=Path(args.output),
        trajectory=not args.no_trajectory,
        ragas=not args.no_ragas,
    )

    print(f"Dataset: {report['dataset']} ({report['num_examples']} examples)")
    print("\n-- Custom checks --")
    for key, value in report["custom_summary"].items():
        print(f"{key}: {value:.0%}")

    if "trajectory_summary" in report:
        print("\n-- Trajectory checks --")
        for key, value in report["trajectory_summary"].items():
            print(f"{key}: {value:.0%}")

    if report.get("ragas_scores"):
        print("\n-- RAGAS scores --")
        for key, value in report["ragas_scores"].items():
            print(f"{key}: {value:.3f}")

    print(f"\nFull report written to: {args.output}")


def mcp_command(args: argparse.Namespace) -> None:
    """Run the MCP server (stdio by default, or streamable-HTTP with --http)."""
    from .mcp import build_server

    settings = get_settings()
    use_http = args.http or settings.mcp_transport == "http"
    server = build_server(settings, port=args.port)

    if use_http:
        server.run(transport="streamable-http")
    else:
        server.run(transport="stdio")


def main() -> None:
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        description="Medical Device Technical Data Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Ingest command
    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Ingest documents into the vector store (incremental by default)",
    )
    ingest_parser.add_argument(
        "-d", "--directory",
        help="Directory containing documents to ingest",
    )
    ingest_mode_group = ingest_parser.add_mutually_exclusive_group()
    ingest_mode_group.add_argument(
        "--full-rebuild",
        action="store_true",
        help="Wipe the collection and manifest, then re-ingest all documents",
    )
    ingest_mode_group.add_argument(
        "--remove",
        metavar="FILE",
        help="Remove a single document (path relative to the documents directory) "
        "and its vectors from the store",
    )
    ingest_parser.set_defaults(func=ingest_command)

    # List documents command
    list_docs_parser = subparsers.add_parser(
        "list-docs",
        help="List documents tracked in the ingestion manifest",
    )
    list_docs_parser.set_defaults(func=list_docs_command)

    # Test connection command
    test_connection_parser = subparsers.add_parser(
        "test-connection",
        help="Probe the DeepSeek connection: latency, token usage, tool-calling support",
    )
    test_connection_parser.set_defaults(func=test_connection_command)

    # Chat command
    chat_parser = subparsers.add_parser(
        "chat",
        help="Start an interactive chat session",
    )
    chat_parser.add_argument(
        "-s", "--session",
        default="default",
        help="Session ID for conversation history",
    )
    chat_parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show retrieved source documents",
    )
    chat_parser.add_argument(
        "--debug",
        action="store_true",
        help="Re-raise errors instead of printing a friendly message",
    )
    chat_parser.set_defaults(func=chat_command)

    # Query command
    query_parser = subparsers.add_parser(
        "query",
        help="Run a single query",
    )
    query_parser.add_argument(
        "question",
        help="Question to ask the agent",
    )
    query_parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show retrieved source documents",
    )
    query_parser.add_argument(
        "--debug",
        action="store_true",
        help="Re-raise errors instead of printing a friendly message",
    )
    query_parser.set_defaults(func=query_command)

    # MCP server command
    mcp_parser = subparsers.add_parser(
        "mcp",
        help="Run the MCP server (stdio by default)",
    )
    mcp_parser.add_argument(
        "--http",
        action="store_true",
        help="Use streamable-HTTP transport instead of stdio",
    )
    mcp_parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port for the HTTP transport (default: settings.mcp_http_port)",
    )
    mcp_parser.set_defaults(func=mcp_command)

    # Eval command
    eval_parser = subparsers.add_parser(
        "eval",
        help="Run the golden-dataset evaluation (RAGAS + custom checks) and write a report",
    )
    eval_parser.add_argument(
        "--dataset",
        default="eval/golden_dataset.jsonl",
        help="Path to the golden-dataset JSONL file (default: eval/golden_dataset.jsonl)",
    )
    eval_parser.add_argument(
        "--output",
        default="eval/report.json",
        help="Path to write the JSON report (default: eval/report.json)",
    )
    eval_parser.add_argument(
        "--no-trajectory",
        action="store_true",
        help="Skip agentic trajectory checks (routing, loop discipline, refusal isolation)",
    )
    eval_parser.add_argument(
        "--no-ragas",
        action="store_true",
        help="Skip RAGAS metrics (faithfulness, answer relevancy, context precision/recall)",
    )
    eval_parser.set_defaults(func=eval_command)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
