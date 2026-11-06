"""Exceptions used across the project.

Every failure that the user can trigger (missing file, malformed JSON,
unexpected model output, missing SDK) is raised as a :class:`ProjectError`
subclass so that :func:`src.cli.main` can report it and exit cleanly instead
of printing a traceback.
"""


class ProjectError(Exception):
    """Base class for every recoverable error of the project."""


class InputFileError(ProjectError):
    """An input file is missing, unreadable or does not contain valid JSON."""


class OutputFileError(ProjectError):
    """The output file could not be written."""


class SchemaValidationError(ProjectError):
    """A function call does not match the schema of the function definition."""


class SdkError(ProjectError):
    """The ``llm_sdk`` package is missing or cannot be initialised."""


class GenerationError(ProjectError):
    """No valid function call could be generated for a prompt."""
