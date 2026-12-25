"""Fixtures for tests that run against the local ClearML server in docker-compose.yml."""

import os
import uuid
from pathlib import Path

import boto3
import pytest

os.environ.setdefault("CLEARML_CONFIG_FILE", str(Path(__file__).parent / "clearml.conf"))

LOCAL_HOSTS = ("http://127.0.0.1", "http://localhost")


@pytest.fixture(scope="session", autouse=True)
def local_server_only() -> None:
    """Refuse to run against anything but a server on this machine: these tests create and delete experiments."""
    from clearml_mcp import api  # noqa: PLC0415 - the config file must be set before the SDK is imported

    host = api.get_session().host
    if not host.startswith(LOCAL_HOSTS):
        pytest.exit(f"Integration tests only run against a local server, not {host}", returncode=1)


@pytest.fixture(scope="session")
def bucket() -> str:
    """Address of a bucket in the local S3 server."""
    store = boto3.client(
        "s3",
        endpoint_url="http://127.0.0.1:59000",
        aws_access_key_id="local-user",
        aws_secret_access_key="local-password",  # noqa: S106 - the throwaway server of docker-compose.yml
    )
    if "clearml" not in [b["Name"] for b in store.list_buckets()["Buckets"]]:
        store.create_bucket(Bucket="clearml")
    return "s3://127.0.0.1:59000/clearml"


@pytest.fixture
def project_name() -> str:
    """Name of a project that no other test uses."""
    return f"itest/{uuid.uuid4().hex[:8]}"
