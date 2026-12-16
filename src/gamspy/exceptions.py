"""Exception classes for GAMSPy"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from gamspy import Options


class GamspyBaseException(Exception):
    """
    Base class of every exception GAMSPy raises.

    Catch this to handle any GAMSPy failure without enumerating the
    individual exception types::

        try:
            model.solve()
        except GamspyBaseException as e:
            ...

    It does not carry any behavior of its own, so no subclass is forced to
    accept a particular constructor signature. Prefer a narrower type when
    you know which failure you want to handle.
    """


class EmptyEquationWarning(UserWarning):
    """Issued after a solve when an equation in the model generated no rows, which usually means that its data is missing."""


class FatalError(GamspyBaseException):
    """Indicates an error that cannot be recovered from. This error should never be caught."""


class GamspyException(GamspyBaseException):
    """
    An error raised while GAMS executed the generated model. This exception can
    be caught and GAMSPy should be able to continue. It deliberately does not
    cover validation, GDX or client errors; catch
    :class:`GamspyBaseException <gamspy.exceptions.GamspyBaseException>`
    for those as well.

    Parameters
    ----------
    message : str
    return_code : int | None
    """

    def __init__(self, message: str, return_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.return_code = return_code


class ValidationError(GamspyBaseException):
    """An error while validating data."""


class GdxException(GamspyBaseException):
    """GDX exception"""


class GmdException(GamspyBaseException):
    """GMD exception"""


class NeosClientException(GamspyBaseException):
    """NeosClient exception"""


class EngineClientException(GamspyBaseException):
    """EngineClient exception"""


class CLIError(GamspyBaseException):
    """
    An error raised by the functions of :mod:`gamspy.cli`, e.g. when a solver
    cannot be installed. The ``gamspy`` command line application reports the
    message and exits with ``return_code``.

    Parameters
    ----------
    message : str
    return_code : int, optional
    """

    def __init__(self, message: str, return_code: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.return_code = return_code


class NeosException(GamspyException):
    """NEOS Server execution exception"""


class LatexException(GamspyException):
    """To latex execution exception"""


class EngineException(GamspyException):
    """
    GAMS Engine execution exception.

    Parameters
    ----------
    message : str
    return_code : int
    status_code : int | None, optional
    """

    def __init__(
        self,
        message: str,
        return_code: int,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message, return_code)
        self.status_code = status_code


class DomainViolationError(GamspyException):
    """
    Raised when GAMS rejects records whose labels are not in the domain of
    their symbol. The records of the symbols in the failed job are read back
    from GAMS afterwards.

    Parameters
    ----------
    message : str
    return_code : int | None
    violations : dict[str, pd.DataFrame]
        Offending records of each symbol, keyed by symbol name.
    """

    def __init__(
        self,
        message: str,
        return_code: int | None,
        violations: dict[str, pd.DataFrame],
    ) -> None:
        super().__init__(message, return_code)
        self.violations = violations


CHUNK_SIZE = 8
FRAME = "=" * 13
LISTING_TRAILER = ("COMPILATION TIME", "EXECUTION TIME", "USER:", "**** FILE SUMMARY")
TRAILER_STAR_LINES = ("**** FILE SUMMARY", "**** USER ERROR(S) ENCOUNTERED")
PAGE_HEADER = re.compile(r"\f?GAMS .* Page \d+\s*$")
MAX_SHOWN_RECORDS = 5


def _format_records(keys: list[tuple[str, ...]], total: int) -> str:
    shown = ", ".join(
        repr(key[0]) if len(key) == 1 else repr(key) for key in keys[:MAX_SHOWN_RECORDS]
    )
    hidden = total - min(len(keys), MAX_SHOWN_RECORDS)
    return f"{shown}, and {hidden} more" if hidden > 0 else shown


def _drop_listing_trailer(lines: list[str]) -> list[str]:
    last_error = max(
        (
            n
            for n, line in enumerate(lines)
            if "****" in line and not line.startswith(TRAILER_STAR_LINES)
        ),
        default=0,
    )
    for n in range(last_error + 1, len(lines)):
        if lines[n].startswith(LISTING_TRAILER) or PAGE_HEADER.match(lines[n]):
            return lines[:n]

    return lines


def _parse_errors(lines: list[str], index: int) -> str:
    error_lines = [lines[index - 1]]
    temp_index = index

    try:
        chunk = lines[temp_index : temp_index + CHUNK_SIZE]

        while any("****" in err_line for err_line in chunk):
            error_lines.extend(chunk)
            temp_index += CHUNK_SIZE
            chunk = lines[temp_index : temp_index + CHUNK_SIZE]
    except IndexError:
        ...

    error_lines = _drop_listing_trailer(error_lines)
    error_message = f"\n\n{FRAME}\nError Summary\n{FRAME}\n{''.join(error_lines)}"

    return error_message.rstrip()


def _customize_exception(
    options: Options,
    job_name: str,
    return_code: int | None,
) -> str:
    error_message = ""
    if options.write_listing_file is False or return_code is None:
        return ""

    if options.listing_file:
        lst_path = (
            options.listing_file
            if os.path.isabs(options.listing_file)
            else os.path.join(os.getcwd(), options.listing_file)
        )
    else:
        lst_path = job_name + ".lst"

    with open(lst_path, encoding="utf-8") as lst_file:
        all_lines = lst_file.readlines()

    num_lines = len(all_lines)
    index = 0
    while index < num_lines:
        line = all_lines[index]

        if line.startswith("****"):
            error_message = _parse_errors(all_lines, index)
            break

        index += 1

    return error_message
