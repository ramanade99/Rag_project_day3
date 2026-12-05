"""MCP hub: keeps one MCP *client session per server* alive on a dedicated asyncio loop thread and exposes a
synchronous, timeout-bounded `call()` to LangGraph nodes. Every call is timed and logged for observability/RCA.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import TimeoutError as FutTimeout

from mcp.client import Client

from .mcp_servers.servers import BUILDERS


class MCPToolError(Exception):
    pass


class MCPToolTimeout(MCPToolError):
    pass


class MCPHub:
    def __init__(self, runtime, timeout_s: float = 3.0):
        self.rt = runtime
        self.timeout = timeout_s
        self.loop = asyncio.new_event_loop()
        self.clients: dict[str, Client] = {}
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="mcp-hub")
        self._thread.start()
        if not self._ready.wait(15):
            raise RuntimeError("MCP hub failed to start")

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._main())

    async def _main(self) -> None:
        self._stop = asyncio.Event()
        servers = {n: b(self.rt) for n, b in BUILDERS.items()}
        from contextlib import AsyncExitStack
        async with AsyncExitStack() as stack:
            for name, srv in servers.items():
                self.clients[name] = await stack.enter_async_context(Client(srv))
            self._ready.set()
            await self._stop.wait()

    def tools(self) -> dict[str, list[str]]:
        async def _l():
            return {n: [t.name for t in (await c.list_tools()).tools] for n, c in self.clients.items()}
        return asyncio.run_coroutine_threadsafe(_l(), self.loop).result(self.timeout)

    def call(self, server: str, tool: str, args: dict, log: list | None = None) -> dict:
        t0 = time.perf_counter()
        rec = {"server": f"mcp-{server}", "tool": tool, "error": None}
        try:
            delay = self.rt.chaos.get("mcp_delay_ms", 0) if self.rt.settings.enable_chaos else 0

            async def _go():
                if delay:
                    await asyncio.sleep(delay / 1000)
                return await self.clients[server].call_tool(tool, args)
            fut = asyncio.run_coroutine_threadsafe(_go(), self.loop)
            res = fut.result(self.timeout)
            if res.is_error:
                raise MCPToolError(res.content[0].text if res.content else "tool error")
            data = res.structured_content if res.structured_content is not None else json.loads(res.content[0].text)
            return data
        except FutTimeout as exc:
            rec["error"] = "timeout"
            raise MCPToolTimeout(f"{server}.{tool} timed out after {self.timeout}s") from exc
        except MCPToolError as exc:
            rec["error"] = str(exc)[:200]
            raise
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"[:200]
            raise MCPToolError(rec["error"]) from exc
        finally:
            rec["ms"] = round((time.perf_counter() - t0) * 1000, 2)
            if log is not None:
                log.append(rec)

    def close(self) -> None:
        if self._stop is not None:
            self.loop.call_soon_threadsafe(self._stop.set)
