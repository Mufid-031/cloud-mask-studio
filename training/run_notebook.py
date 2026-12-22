from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import nbformat
from nbformat.v4 import new_output


class TeeStream(io.TextIOBase):
    def __init__(self, orig, buf: io.StringIO) -> None:
        self.orig = orig
        self.buf = buf

    def write(self, s: str) -> int:
        self.orig.write(s)
        self.orig.flush()
        return self.buf.write(s)

    def flush(self) -> None:
        self.orig.flush()


def main() -> None:
    import os
    nb_dir = Path(__file__).resolve().parent
    os.chdir(nb_dir)
    nb_path = nb_dir / "Train_Hybrid_UNet_ResNet34_CloudSEN12.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    ns: dict = {"__name__": "__main__"}
    exec_count = 1

    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        src = cell.source
        print(f"\n=== Running Cell {idx + 1} ===", flush=True)
        buf = io.StringIO()
        tee = TeeStream(sys.stdout, buf)
        with redirect_stdout(tee):
            exec(compile(src, f"<cell-{idx + 1}>", "exec"), ns, ns)
        cell.execution_count = exec_count
        exec_count += 1
        out_text = buf.getvalue()
        cell.outputs = (
            [new_output(output_type="stream", name="stdout", text=out_text)] if out_text else []
        )
        nbformat.write(nb, nb_path)

    print("\nAll notebook cells executed and outputs saved!", flush=True)


if __name__ == "__main__":
    main()
