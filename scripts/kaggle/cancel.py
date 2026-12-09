"""Cancel a queued or running Kaggle kernel version. Keeps the notebook, its inputs and saved outputs;
cancelling a finished version is a no-op. Run as `scripts/kaggle/kaggle kernels cancel OWNER/SLUG`."""

from __future__ import annotations

import argparse
import json
import re

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import (
    ApiCancelKernelSessionRequest,
    ApiDownloadKernelOutputRequest,
    ApiGetKernelSessionStatusRequest,
)
from requests import HTTPError

# The public API cancels by session id but returns none for a kernel reference. The output-download
# redirect names the session of the requested version, queued and running ones included.
SESSION = re.compile(r"/kernels/output/download_zip/(\d+)$")


def session_id(kernels, owner: str, slug: str, version: int | None) -> int:
    request = ApiDownloadKernelOutputRequest()
    request.owner_slug = owner
    request.kernel_slug = slug
    request.version_number = version
    try:
        response = kernels.download_kernel_output(request)
    except HTTPError as error:
        # The client follows the redirect; an unfinished session's archive does not exist yet.
        if not error.response.history:
            raise SystemExit(f"{owner}/{slug} version {version or 'latest'}: {error}") from None
        response = error.response
    for hop in response.history:
        match = SESSION.search(hop.headers.get("Location", ""))
        if match:
            return int(match.group(1))
    raise SystemExit(f"{owner}/{slug}: no session for version {version or 'latest'}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="kaggle kernels cancel", description=__doc__)
    parser.add_argument("kernel", metavar="OWNER/SLUG")
    parser.add_argument("--version", type=int, help="kernel version number (default: latest)")
    args = parser.parse_args()
    owner, _, slug = args.kernel.partition("/")
    if not owner or not slug:
        parser.error("kernel must be OWNER/SLUG")
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as client:
        kernels = client.kernels.kernels_api_client
        session = session_id(kernels, owner, slug, args.version)
        cancel = ApiCancelKernelSessionRequest()
        cancel.kernel_session_id = session
        error = kernels.cancel_kernel_session(cancel).error_message
        if error:
            raise SystemExit(f"{args.kernel} session {session}: {error}")
        result = {"kernel": args.kernel, "version": args.version, "session": session}
        if args.version is None:
            status = ApiGetKernelSessionStatusRequest()
            status.user_name = owner
            status.kernel_slug = slug
            result["status"] = kernels.get_kernel_session_status(status).status.name
        print(json.dumps(result))


if __name__ == "__main__":
    main()
