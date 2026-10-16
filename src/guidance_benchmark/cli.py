"""Public command dispatcher; disk and historical analysis subcommands remain available."""

from __future__ import annotations


def main(argv: list[str] | None = None) -> None:
    from guidance_benchmark.disk.cli import main as dispatch

    dispatch(argv)


if __name__ == "__main__":
    main()
