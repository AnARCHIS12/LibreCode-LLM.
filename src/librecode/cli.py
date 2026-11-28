import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="librecode")
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan", help="scan a local source repository into JSONL")
    scan.add_argument("root", type=Path)
    scan.add_argument("output", type=Path)
    scan.add_argument("--extensions", default=".c,.h,.cpp,.hpp,.rs,.go,.py,.sh,.toml,.yaml,.yml")
    scan.add_argument("--max-file-bytes", type=int, default=1_048_576)
    args = parser.parse_args()
    if args.command == "scan":
        from librecode.data.scan import scan_repository
        extensions = {item.strip().lower() for item in args.extensions.split(",")}
        count = scan_repository(args.root, args.output, extensions, args.max_file_bytes)
        print(f"Collected {count} source files into {args.output}")


if __name__ == "__main__":
    main()
