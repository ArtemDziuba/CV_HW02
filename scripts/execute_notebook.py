"""Execute a notebook in the current environment and checkpoint outputs per cell.

Usage: python scripts/execute_notebook.py path/to/experiment.ipynb
Run from the repository root. No experiment is selected or launched implicitly.
"""
import asyncio
from pathlib import Path
import sys
import time

import nbformat
from nbclient import NotebookClient


async def execute(path):
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=14400, kernel_name='pet-research',
                            resources={'metadata': {'path': str(Path.cwd())}})
    started = time.monotonic()
    async with client.async_setup_kernel():
        try:
            for index, cell in enumerate(notebook.cells):
                if cell.cell_type == 'code':
                    print(f'Cell {index}: {cell.source.splitlines()[0]}', flush=True)
                    await client.async_execute_cell(cell, index)
                    print(f'Cell {index} finished ({time.monotonic()-started:.1f}s elapsed)', flush=True)
                nbformat.write(notebook, path)
        finally:
            nbformat.write(notebook, path)


if __name__ == '__main__':
    asyncio.run(execute(Path(sys.argv[1]).resolve()))
