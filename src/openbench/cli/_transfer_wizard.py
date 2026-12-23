"""Interactive file selection and overwrite protection for YAML transfers."""

from shutil import copyfileobj
from tempfile import NamedTemporaryFile

import click

from openbench.cli._options import expand_path, pasted_path
from openbench.cli._scan_outputs import validate_destinations
from openbench.cli._wizard import BackRequested, confirm, prompt


def source_path(label):
    while True:
        path = expand_path(pasted_path(prompt(label)))
        if path.is_file():
            return path
        click.echo(f"File not found: {path}")


def _stamp(path):
    try:
        stat = path.lstat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def output_path(default, action, *, source=None):
    while True:
        target = expand_path(pasted_path(prompt("Output YAML", default=default)))
        try:
            validate_destinations(target, None, None, ())
        except click.ClickException as exc:
            click.echo(exc.format_message())
            continue
        before = _stamp(target)
        exists = before is not None
        if source and exists and source.samefile(target):
            click.echo("Input and output cannot be the same file.")
            continue
        if target.suffix.lower() not in {".yaml", ".yml"}:
            click.echo("Use a .yaml or .yml output path.")
            continue
        click.echo(f"{action} -> {target}")
        try:
            if not confirm("Back up and overwrite existing file?" if exists else "Write file?", default=False):
                return None
        except BackRequested:
            continue
        try:
            if _stamp(target) != before:
                raise click.ClickException(f"Destination changed during confirmation: {target}. Try again.")
            if exists:
                with (
                    target.open("rb") as src,
                    NamedTemporaryFile(
                        dir=target.parent, prefix=target.name + ".", suffix=".bak", delete=False
                    ) as backup,
                ):
                    copyfileobj(src, backup)
                click.echo(f"Backup: {backup.name}")
                if _stamp(target) != before:
                    raise click.ClickException(f"Destination changed during backup: {target}. Try again.")
        except OSError as exc:
            raise click.ClickException(f"Could not back up {target}: {exc}") from exc
        return target
