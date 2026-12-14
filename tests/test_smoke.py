import hackathon
from hackathon.cli import build_parser


def test_package_imports_and_cli_parses() -> None:
    assert hackathon.__version__ == "0.1.0"
    args = build_parser().parse_args(["--in", "/tmp/in", "--out", "/tmp/out"])
    assert args.input_path == "/tmp/in"
    assert args.output_dir == "/tmp/out"
