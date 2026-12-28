"""One-off test: can a GitHub runner read عیار / کارا history through iran-brokers-mcp?"""
import asyncio
import json

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

TOOLS = ("br_search", "br_history")


def attr(obj, *names):
    """Read a field under either the old or the new MCP SDK name."""
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    raise AttributeError(f"{type(obj).__name__}: none of {names}")


async def main():
    params = StdioServerParameters(command="iran-brokers-mcp")
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        schema = {
            t.name: attr(t, "input_schema", "inputSchema")
            for t in (await s.list_tools()).tools
            if t.name in TOOLS
        }
        print("SCHEMA", json.dumps(schema, ensure_ascii=False))

        async def call(name, args):
            res = await s.call_tool(name, args)
            text = "".join(getattr(c, "text", "") for c in res.content)
            failed = attr(res, "is_error", "isError")
            print(f"\n== {name} {json.dumps(args, ensure_ascii=False)} error={failed} len={len(text)}")
            print(text[:2500])

        props = schema["br_search"].get("properties", {})
        arg = next((k for k in ("query", "q", "text", "term") if k in props), None)
        if arg is None:
            print("Unknown search argument; see SCHEMA above")
            return
        for symbol in ("عیار", "کارا"):
            await call("br_search", {arg: symbol})


asyncio.run(main())

