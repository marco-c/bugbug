"""Prepare Android browsers before forwarding calls to their DevTools MCP servers.

The existing MCP servers connect to the browsers' debugging endpoints, but do
not handle our Android app setup or foreground switching. This proxy starts or
activates the appropriate browser before each tool call, installs any extensions
requested by the task, and forwards the call to the existing server. It also
restarts Firefox after a reset so a Puppeteer script can take over its session.

Keeping this preparation here lets the agent use the existing browser tools
without having to issue separate Android setup commands between tool calls.
Callers launch this module with a browser identifier, extension slugs, and the
upstream MCP server command.
"""

import asyncio
import base64
import contextlib
import json
import logging
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.server import create_proxy
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
from mcp.types import CallToolRequestParams

from autowebcompat_tools.amo import download, extract_extension_id, resolve_xpi_url
from autowebcompat_tools.browser import RemoteAndroidBrowser

logger = logging.getLogger(__name__)


async def install_extension(upstream: Client, slug: str) -> None:
    """Install a signed AMO addon using the upstream MCP connection."""

    def fetch() -> tuple[str, str, str]:
        with tempfile.TemporaryDirectory(prefix="android-addon-") as tmp:
            url, version = resolve_xpi_url(slug)
            path = Path(tmp) / "addon.xpi"
            download(url, path)
            return (
                version,
                extract_extension_id(path),
                base64.b64encode(path.read_bytes()).decode("ascii"),
            )

    version, extension_id, encoded = await asyncio.to_thread(fetch)
    logger.info("Installing Android extension %s %s through Firefox MCP", slug, version)
    result = await upstream.call_tool(
        "install_extension",
        {"type": "base64", "value": encoded, "permanent": True},
        raise_on_error=False,
    )
    text = "\n".join(block.text for block in result.content if block.type == "text")
    if result.is_error or f"ID: {extension_id}" not in text:
        raise RuntimeError(f"Android extension installation failed: {text}")


class AndroidSetup(Middleware):
    def __init__(
        self,
        browser: RemoteAndroidBrowser,
        upstream: Client,
        extensions: Sequence[str] = (),
    ) -> None:
        self.browser = browser
        self.upstream = upstream
        self.extensions = extensions
        self.started = False
        self.installed = False
        self.lock = asyncio.Lock()

    async def on_call_tool(
        self,
        context: MiddlewareContext[CallToolRequestParams],
        call_next: CallNext[CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        async with self.lock:
            with contextlib.redirect_stdout(sys.stderr):
                if self.started:
                    await asyncio.to_thread(self.browser.activate)
                else:
                    await asyncio.to_thread(self.browser.start, fresh=True)
            self.started = True
            if not self.installed:
                for slug in self.extensions:
                    await install_extension(self.upstream, slug)
                self.installed = True
            result = await call_next(context)
            if context.message.name == "restart_firefox":
                self.started = False
                with contextlib.redirect_stdout(sys.stderr):
                    await asyncio.to_thread(self.browser.start)
                self.started = True
            return result


async def serve(
    browser: RemoteAndroidBrowser,
    command: Sequence[str],
    extensions: Sequence[str] = (),
) -> None:
    transport = StdioTransport(command=command[0], args=list(command[1:]))
    async with Client(transport, timeout=180) as upstream:
        proxy = create_proxy(upstream, name="android-devtools")
        proxy.add_middleware(AndroidSetup(browser, upstream, extensions))
        await proxy.run_async(transport="stdio", show_banner=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    marker, encoded_extensions, *command = sys.argv[1:]
    asyncio.run(
        serve(
            RemoteAndroidBrowser.parse(marker), command, json.loads(encoded_extensions)
        )
    )
