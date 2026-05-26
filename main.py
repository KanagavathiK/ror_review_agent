"""
main.py  –  CLI entry point for the ROR Review Agent

Usage examples:

  # Analyse a specific comparison URL
  python main.py "http://10.2.151.181:3002/get_report_comparison2?stream=Teamforge&reports=CTF_25.1_Alma8.10_Build154_Benchmark1,CTF_26.0_Build109_14052026_2311_Rhel8.10_ROR"

  # Show verbose agent reasoning steps
  python main.py --verbose "http://10.2.151.181:3002/..."

  # Override stream
  python main.py --stream Teamforge "http://10.2.151.181:3002/..."
"""

import argparse
import sys

from agent import run_analysis


BANNER = """
╔══════════════════════════════════════════════════════════╗
║           ROR Test Run Review Agent  (AI-powered)        ║
╚══════════════════════════════════════════════════════════╝
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyse a daily ROR test run comparison report and give a verdict.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "url",
        help="Full URL of the comparison dashboard page",
    )
    parser.add_argument(
        "--stream",
        default="Teamforge",
        help="Stream name (default: Teamforge)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print agent tool-call reasoning steps",
    )

    args = parser.parse_args()

    print(BANNER)
    print(f"  Report URL : {args.url}")
    print(f"  Stream     : {args.stream}")
    print(f"  Verbose    : {args.verbose}")
    print()

    try:
        verdict = run_analysis(url=args.url, stream=args.stream, verbose=args.verbose)
    except KeyboardInterrupt:
        print("\n[Interrupted]")
        sys.exit(1)
    except Exception as exc:
        print(f"\n[ERROR] Agent failed: {exc}")
        sys.exit(2)

    print("=" * 60)
    print(verdict)
    print("=" * 60)


if __name__ == "__main__":
    main()
