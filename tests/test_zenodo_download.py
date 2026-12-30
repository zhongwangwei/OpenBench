import hashlib
import io
from dataclasses import replace
from http.client import HTTPMessage, IncompleteRead
from unittest.mock import Mock
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from openbench.config.schema import ZenodoFile
from openbench.data import zenodo
from openbench.util.exceptions import DataProcessingError

_PAYLOAD = b"reference data"
_SOURCE = ZenodoFile(
    record_id=12345,
    filename="reference.nc",
    size=len(_PAYLOAD),
    sha256=hashlib.sha256(_PAYLOAD).hexdigest(),
)


class _Opener:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def open(self, request, *, timeout):
        self.calls.append((request.full_url, request.get_header("User-agent"), timeout))
        if isinstance(self.payload, Exception):
            raise self.payload
        return io.BytesIO(self.payload)


def _stub_zenodo(monkeypatch, payload=_PAYLOAD):
    opener = _Opener(payload)
    monkeypatch.setattr(zenodo, "build_opener", lambda *args: opener)
    return opener


def test_progress_reports_intermediate_bytes_without_spamming_or_claiming_success(caplog, monkeypatch):
    caplog.set_level("INFO", logger="openbench.zenodo")
    monkeypatch.setattr(zenodo.time, "monotonic", lambda: 10)
    last = zenodo._report_transfer(1024, 4096, 0)
    zenodo._report_transfer(2048, 4096, last)
    zenodo._report_transfer(4096, 4096, 0)
    assert [line.strip() for line in caplog.messages] == ["25% (1,024 of 4,096 bytes)"]


def test_download_validates_and_reuses_local_file(tmp_path, monkeypatch):
    opener = _stub_zenodo(monkeypatch)
    destination = tmp_path / "nested" / _SOURCE.filename

    assert zenodo.download_missing_file(_SOURCE, destination)
    assert destination.read_bytes() == _PAYLOAD
    assert list(destination.parent.iterdir()) == [destination]
    assert not zenodo.download_missing_file(_SOURCE, destination)
    assert len(opener.calls) == 1
    url, agent, timeout = opener.calls[0]
    assert url == "https://zenodo.org/api/records/12345/files/reference.nc/content"
    assert agent.startswith("OpenBench")
    assert timeout > 0


@pytest.mark.parametrize("bad_checksum", [None, "part", "assembled"])
def test_download_assembles_and_verifies_parts_in_order(tmp_path, monkeypatch, bad_checksum):
    payloads = (_PAYLOAD[:5], _PAYLOAD[5:])
    parts = tuple(
        ZenodoFile(12345, f"{_SOURCE.filename}.part{index:02d}", len(payload), hashlib.sha256(payload).hexdigest())
        for index, payload in enumerate(payloads, start=1)
    )
    source = replace(_SOURCE, parts=parts)
    if bad_checksum == "part":
        source = replace(source, parts=(parts[0], replace(parts[1], sha256="0" * 64)))
    elif bad_checksum == "assembled":
        source = replace(source, sha256="0" * 64)
    opener = _stub_zenodo(monkeypatch)
    requested = []

    def open_part(request, *, timeout):
        index = len(requested)
        requested.append(request.full_url)
        return io.BytesIO(payloads[index])

    monkeypatch.setattr(opener, "open", open_part)
    destination = tmp_path / "reference" / _SOURCE.filename
    validated = []

    def validate(staged):
        assert not destination.exists()
        validated.append(staged.read_bytes())

    if bad_checksum:
        with pytest.raises(DataProcessingError, match="SHA-256 mismatch"):
            zenodo.download_missing_file(source, destination, validate_staged=validate)
        assert list(destination.parent.iterdir()) == []
        assert validated == []
    else:
        assert zenodo.download_missing_file(source, destination, validate_staged=validate)
        assert destination.read_bytes() == _PAYLOAD
        assert not zenodo.download_missing_file(source, destination, validate_staged=validate)
        assert validated == [_PAYLOAD]
    assert requested == [f"https://zenodo.org/api/records/12345/files/{part.filename}/content" for part in parts]


@pytest.mark.parametrize("short_response", [False, True])
def test_whole_download_retries_an_incomplete_response(tmp_path, monkeypatch, short_response):
    opener = _stub_zenodo(monkeypatch)
    monkeypatch.setattr(zenodo.time, "sleep", lambda _delay: None)
    first = _PAYLOAD[:-2]
    requests = []

    def open_response(request, *, timeout):
        requests.append(request)
        if len(requests) == 1:
            if short_response:
                return io.BytesIO(first)
            raise IncompleteRead(first, 2)
        return io.BytesIO(_PAYLOAD)

    monkeypatch.setattr(opener, "open", open_response)
    destination = tmp_path / "data" / _SOURCE.filename

    assert zenodo.download_missing_file(_SOURCE, destination)
    assert destination.read_bytes() == _PAYLOAD
    assert len(requests) == 2
    assert all(request.get_header("Range") is None for request in requests)
    assert list(destination.parent.iterdir()) == [destination]


def _range_response(body, status, content_range=None):
    response = io.BytesIO(body)
    response.status = status
    response.headers = {"Content-Range": content_range}
    return response


def test_split_download_uses_larger_ranges_and_assembles_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(zenodo, "_RANGE_THRESHOLD", 4)
    monkeypatch.setattr(zenodo, "_RANGE_SIZE", 4)
    monkeypatch.setattr(zenodo, "_PART_RANGE_SIZE", 8)
    payloads = {"part01": _PAYLOAD[:9], "part02": _PAYLOAD[9:]}
    parts = tuple(
        ZenodoFile(12345, name, len(payload), hashlib.sha256(payload).hexdigest()) for name, payload in payloads.items()
    )
    requests = []

    def open_part(request, *, timeout):
        name = request.full_url.split("/")[-2]
        start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        requests.append((name, start, end))
        payload = payloads[name]
        return _range_response(payload[start : end + 1], 206, f"bytes {start}-{end}/{len(payload)}")

    opener = _stub_zenodo(monkeypatch)
    monkeypatch.setattr(opener, "open", open_part)
    destination = tmp_path / _SOURCE.filename

    assert zenodo.download_missing_file(replace(_SOURCE, parts=parts), destination)
    assert destination.read_bytes() == _PAYLOAD
    assert sorted(requests) == [("part01", 0, 7), ("part01", 8, 8), ("part02", 0, 4)]


@pytest.mark.parametrize(
    ("headers", "delay", "ranged"),
    [
        ({"Retry-After": "8"}, 8, True),
        ({"Retry-After": "Thu, 01 Jan 1970 00:00:36 GMT"}, 6, False),
        ({"X-RateLimit-Reset": "45"}, 15, True),
        ({"Retry-After": "0", "X-RateLimit-Reset": "45"}, 15, False),
        ({"Retry-After": "invalid", "X-RateLimit-Reset": "29"}, 60, False),
    ],
)
def test_download_respects_zenodo_rate_limit(tmp_path, monkeypatch, headers, delay, ranged, caplog):
    caplog.set_level("INFO", logger="openbench.zenodo")
    message = HTTPMessage()
    for key, value in headers.items():
        message[key] = value
    if ranged:
        monkeypatch.setattr(zenodo, "_RANGE_THRESHOLD", 4)
    opener = _stub_zenodo(monkeypatch)
    requests, waits = [], []
    monkeypatch.setattr(zenodo.time, "time", lambda: 30)
    monkeypatch.setattr(zenodo.time, "sleep", waits.append)

    def open_response(request, *, timeout):
        request_range = request.get_header("Range")
        requests.append(request_range)
        if len(requests) == 1:
            raise HTTPError(request.full_url, 429, "Too many requests", message, None)
        if ranged:
            return _range_response(_PAYLOAD, 206, f"bytes 0-{len(_PAYLOAD) - 1}/{len(_PAYLOAD)}")
        return io.BytesIO(_PAYLOAD)

    monkeypatch.setattr(opener, "open", open_response)
    destination = tmp_path / _SOURCE.filename

    assert zenodo.download_missing_file(_SOURCE, destination)
    assert destination.read_bytes() == _PAYLOAD
    assert waits == [delay]
    assert f"HTTP 429, retrying in {delay} s" in caplog.text
    assert requests == [f"bytes=0-{len(_PAYLOAD) - 1}" if ranged else None] * 2


def test_slow_range_retries_only_missing_bytes_with_longer_timeouts(monkeypatch):
    opener = _stub_zenodo(monkeypatch)
    monkeypatch.setattr(zenodo.time, "sleep", lambda _: None)
    opener.open = Mock(
        side_effect=[
            _range_response(b"ab", 206, "bytes 0-3/4"),
            TimeoutError("slow response"),
            _range_response(b"cd", 206, "bytes 2-3/4"),
        ]
    )
    assert zenodo._download_range("https://zenodo.org/file", 4, 0, range_size=4) == b"abcd"
    calls = opener.open.call_args_list
    assert [c.args[0].get_header("Range") for c in calls] == ["bytes=0-3", "bytes=2-3", "bytes=2-3"]
    assert [c.kwargs["timeout"] for c in calls] == [45, 60, 120]


def test_large_download_retries_a_truncated_range(tmp_path, monkeypatch):
    monkeypatch.setattr(zenodo, "_RANGE_THRESHOLD", 4)
    monkeypatch.setattr(zenodo, "_RANGE_SIZE", 4)
    monkeypatch.setattr(zenodo, "_RANGE_WORKERS", 2)
    attempts = []

    def open_range(request, *, timeout):
        assert request.full_url == "https://zenodo.org/api/records/12345/files/reference.nc/content"
        first, last = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        attempts.append((first, last))
        body = _PAYLOAD[first : last + 1]
        if first == 4 and attempts.count((first, last)) == 1:
            body = body[:-1]
        return _range_response(body, 206, f"bytes {first}-{last}/{len(_PAYLOAD)}")

    opener = _stub_zenodo(monkeypatch)
    monkeypatch.setattr(opener, "open", open_range)
    destination = tmp_path / "data" / _SOURCE.filename

    assert zenodo.download_missing_file(_SOURCE, destination)
    assert destination.read_bytes() == _PAYLOAD
    assert sorted(attempts) == [(0, 3), (4, 7), (7, 7), (8, 11), (12, 13)]
    assert list(destination.parent.iterdir()) == [destination]


@pytest.mark.parametrize("mode", ["wrong_range", "range_ignored"])
def test_large_download_handles_unexpected_range_responses(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(zenodo, "_RANGE_THRESHOLD", 4)
    requests = []

    def open_response(request, *, timeout):
        header = request.get_header("Range")
        requests.append(header)
        if mode == "wrong_range":
            return _range_response(_PAYLOAD, 206, f"bytes 1-13/{len(_PAYLOAD)}")
        return _range_response(_PAYLOAD, 200)

    opener = _stub_zenodo(monkeypatch)
    monkeypatch.setattr(opener, "open", open_response)
    destination = tmp_path / "data" / _SOURCE.filename

    if mode == "wrong_range":
        with pytest.raises(DataProcessingError, match="unexpected byte range"):
            zenodo.download_missing_file(_SOURCE, destination)
        assert not list(destination.parent.iterdir())
        assert requests == ["bytes=0-13"]
    else:
        assert zenodo.download_missing_file(_SOURCE, destination)
        assert destination.read_bytes() == _PAYLOAD
        assert requests == ["bytes=0-13", None]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (_PAYLOAD[:-1], "size mismatch"),
        (_PAYLOAD + b"+", "exceeds its configured size"),
        (b"x" * len(_PAYLOAD), "SHA-256 mismatch"),
        (HTTPError("https://zenodo.org", 403, "Forbidden", {}, None), "HTTP Error 403"),
        (HTTPError("https://zenodo.org", 429, "Too many requests", {}, None), "HTTP Error 429"),
    ],
)
def test_download_failure_keeps_no_partial_files(tmp_path, monkeypatch, payload, message):
    _stub_zenodo(monkeypatch, payload)
    monkeypatch.setattr(zenodo.time, "sleep", lambda _delay: None)
    destination = tmp_path / "data" / _SOURCE.filename

    with pytest.raises(DataProcessingError, match=message):
        zenodo.download_missing_file(_SOURCE, destination)

    assert not list(destination.parent.iterdir())


def test_rejected_staged_file_is_never_installed(tmp_path, monkeypatch):
    _stub_zenodo(monkeypatch)
    destination = tmp_path / "data" / _SOURCE.filename
    link = Mock()
    monkeypatch.setattr(zenodo.os, "link", link)

    def reject(staged):
        assert staged.read_bytes() == _PAYLOAD
        assert not destination.exists()
        raise DataProcessingError("missing published year")

    with pytest.raises(DataProcessingError, match="missing published year"):
        zenodo.download_missing_file(_SOURCE, destination, validate_staged=reject)
    link.assert_not_called()
    assert not list(destination.parent.iterdir())


def test_download_does_not_replace_a_concurrent_local_file(tmp_path, monkeypatch):
    _stub_zenodo(monkeypatch)
    destination = tmp_path / "data" / _SOURCE.filename

    def local_file_appeared(*_args):
        destination.write_bytes(b"existing local data")
        raise FileExistsError

    monkeypatch.setattr(zenodo.os, "link", local_file_appeared)

    validate = Mock()
    assert not zenodo.download_missing_file(_SOURCE, destination, validate_staged=validate)
    validate.assert_called_once()
    assert validate.call_args.args[0] != destination
    assert destination.read_bytes() == b"existing local data"
    assert list(destination.parent.iterdir()) == [destination]


def test_download_rejects_an_occupied_nonfile_target(tmp_path, monkeypatch):
    opener = _stub_zenodo(monkeypatch)
    destination = tmp_path / _SOURCE.filename
    destination.mkdir()

    with pytest.raises(DataProcessingError, match="not a regular file"):
        zenodo.download_missing_file(_SOURCE, destination)

    assert destination.is_dir()
    assert not opener.calls


@pytest.mark.parametrize(
    "filename",
    [
        "../reference.nc",
        r"folder\reference.nc",
        "..",
        "C:x.nc",
        ".hidden.nc",
        "CON.nc",
        "file.nc:stream",
        "NUL.nc4",
        "unsafe.exe",
    ],
)
def test_download_rejects_a_path_as_the_remote_filename(tmp_path, monkeypatch, filename):
    opener = _stub_zenodo(monkeypatch)

    with pytest.raises(DataProcessingError, match="plain filename"):
        zenodo.download_missing_file(replace(_SOURCE, filename=filename), tmp_path / _SOURCE.filename)

    assert not opener.calls


@pytest.mark.parametrize("url", ["http://zenodo.org/download", "https://example.org/download"])
def test_redirect_stays_on_https_zenodo(url):
    request = Request("https://zenodo.org/api/records/12345/files/reference.nc/content")
    with pytest.raises(URLError, match="redirected outside HTTPS zenodo.org"):
        zenodo._ZenodoRedirect().redirect_request(request, None, 302, "Found", {}, url)


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("read timed out"),
        URLError(TimeoutError("timed out")),
        URLError("network unavailable"),
        HTTPError("https://zenodo.org", 408, "Request Timeout", {}, None),
        HTTPError("https://zenodo.org", 503, "Service unavailable", {}, None),
    ],
)
def test_whole_download_retries_transient_open_failure(tmp_path, monkeypatch, error):
    opener = _stub_zenodo(monkeypatch)
    waits = []
    monkeypatch.setattr(zenodo.time, "sleep", waits.append)
    opener.open = Mock(side_effect=[error, io.BytesIO(_PAYLOAD)])
    destination = tmp_path / _SOURCE.filename
    assert zenodo.download_missing_file(_SOURCE, destination)
    assert destination.read_bytes() == _PAYLOAD
    assert opener.open.call_count == 2 and waits == [1]


def test_interrupted_whole_file_restarts_without_reusing_bad_bytes(tmp_path, monkeypatch):
    class BrokenResponse(io.BytesIO):
        def read(self, size):
            if self.tell():
                raise ConnectionResetError("connection reset")
            return super().read(3)

    opener = _stub_zenodo(monkeypatch)
    waits = []
    monkeypatch.setattr(zenodo.time, "sleep", waits.append)
    opener.open = Mock(side_effect=[BrokenResponse(b"bad"), io.BytesIO(_PAYLOAD)])
    destination = tmp_path / _SOURCE.filename
    assert zenodo.download_missing_file(_SOURCE, destination)
    assert destination.read_bytes() == _PAYLOAD
    assert opener.open.call_count == 2 and waits == [1]


@pytest.mark.parametrize("code,expected", [(403, 1), (404, 1), (408, 3), (429, 3), (502, 3)])
def test_whole_download_has_a_bounded_http_retry_budget(tmp_path, monkeypatch, code, expected):
    opener = _stub_zenodo(monkeypatch, HTTPError("https://zenodo.org", code, "error", {"Retry-After": "3"}, None))
    waits = []
    monkeypatch.setattr(zenodo.time, "sleep", waits.append)
    destination = tmp_path / "data" / _SOURCE.filename
    with pytest.raises(DataProcessingError, match=f"HTTP Error {code}"):
        zenodo.download_missing_file(_SOURCE, destination)
    assert len(opener.calls) == expected and len(waits) == expected - 1
    assert not list(destination.parent.iterdir())


def test_rejects_unsafe_part_before_requesting_any_part(tmp_path, monkeypatch):
    opener = _stub_zenodo(monkeypatch)
    source = replace(
        _SOURCE, parts=(replace(_SOURCE, size=1), replace(_SOURCE, filename="D:x.nc", size=len(_PAYLOAD) - 1))
    )
    with pytest.raises(DataProcessingError, match="plain filename"):
        zenodo.download_missing_file(source, tmp_path / _SOURCE.filename)
    assert not opener.calls


@pytest.mark.parametrize("ranged", [False, True])
@pytest.mark.parametrize(
    "code,headers",
    [(429, {"Retry-After": "999999"}), (503, {"Retry-After": "999999"}), (429, {"X-RateLimit-Reset": "9999999999"})],
)
def test_excessive_retry_delay_does_not_sleep_or_retry_early(tmp_path, monkeypatch, ranged, code, headers):
    if ranged:
        monkeypatch.setattr(zenodo, "_RANGE_THRESHOLD", 4)
    waits = []
    monkeypatch.setattr(zenodo.time, "sleep", waits.append)
    opener = _stub_zenodo(monkeypatch, HTTPError("https://zenodo.org", code, "busy", headers, None))
    destination = tmp_path / "data" / _SOURCE.filename
    with pytest.raises(DataProcessingError, match="retry budget.*[Rr]etry"):
        zenodo.download_missing_file(_SOURCE, destination)
    assert waits == []
    assert len(opener.calls) == 1
    assert not list(destination.parent.iterdir())
