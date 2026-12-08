from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from gamspy import Container

logger = logging.getLogger("MULTI-OBJECTIVE")


class SavepointRecorder:
    """
    Records a per-iteration GDX snapshot during a MOO solve loop (which may
    span multiple phases, e.g. a payoff-table phase followed by a method's
    main loop - a single recorder can be shared across all of them). Once
    the final Pareto points are known, in their final output order, pass the
    recorded path for each one (or `None`, for a point with no recorded
    savepoint) to `finalize()`, which copies them to their final location,
    named by row number in the returned DataFrame (0-based).
    """

    def __init__(
        self, container: Container, enabled: bool, debug: int, method: str
    ) -> None:
        self.enabled = enabled
        self.debug = debug
        self.method = method
        self._container = container
        self._labels_by_path: dict[Path, int | str] = {}

    def record_iteration(self, label: int | str) -> Path | None:
        if not self.enabled:
            return None

        scratch_dir = Path(self._container._process_directory)
        path = scratch_dir / f"{self.method}_{label}.gdx"
        self._container.write(path, compress=True)
        self._labels_by_path[path] = label
        if self.debug >= 2:
            logger.debug(
                f"Recorded scratch savepoint for {self.method} {label!r} at {path}."
            )
        return path

    def finalize(
        self,
        source_paths: list[Path | None],
        savepoint_dir: str | Path | None,
        savepoint_filename: str | None,
    ) -> list[Path] | None:
        """`source_paths`: one entry per final Pareto point, in output order
        (as returned by `record_iteration`; `None` for a point with no
        recorded savepoint). Returns the absolute paths of the written files
        in that order, or `None` if savepoints are disabled."""
        if not self.enabled:
            return None

        out_dir = (Path(savepoint_dir) if savepoint_dir else Path.cwd()).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = savepoint_filename if savepoint_filename is not None else self.method
        if prefix:
            prefix += "_"
        n_points = sum(p is not None for p in source_paths)
        logger.debug(
            f"Writing {n_points} savepoint(s) to {out_dir} (prefix={prefix!r})."
        )

        final_paths = []
        debug_rows = []
        for row_number, source in enumerate(source_paths):
            if source is None:
                continue
            dst = out_dir / f"{prefix}{row_number}.gdx"
            if dst.exists():
                dst.unlink()
            shutil.copyfile(source, dst)
            final_paths.append(dst)
            debug_rows.append((dst.name, self._labels_by_path.get(source), row_number))

        if self.debug >= 1:
            map_path = out_dir / "savepoint_iteration_map.csv"
            pd.DataFrame(
                debug_rows, columns=["savepoint_file", "iteration", "pareto_point"]
            ).to_csv(map_path, index=False)
            logger.debug(f"Wrote {map_path} ({len(debug_rows)} row(s)).")

        # Scratch files are kept with `debugging_level="keep"`, like the
        # container's other temporary files.
        if self._container._debugging_level != "keep":
            for scratch_path in self._labels_by_path:
                scratch_path.unlink(missing_ok=True)
        self._labels_by_path.clear()

        return final_paths
