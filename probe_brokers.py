"""One-off test: can a GitHub runner read عیار / کارا history through iran-brokers-mcp?"""
import asyncio
import json

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

TOOLS = ("br_search", "br_history")


async def main():
    params = StdioServerParameters(command="iran-brokers-mcp")
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        schema = {t.name: t.inputSchema for t in (await s.list_tools()).tools if t.name in TOOLS}
        print("SCHEMA", json.dumps(schema, ensure_ascii=False))

        async def call(name, args):
            res = await s.call_tool(name, args)
            text = "".join(getattr(c, "text", "") for c in res.content)
            print(f"\n== {name} {json.dumps(args, ensure_ascii=False)} error={res.isError} len={len(text)}")
            print(text[:2500])

        arg = next((k for k in ("query", "q", "text", "term") if k in schema["br_search"]["properties"]), None)
        if arg:
            for symbol in ("عیار", "کارا"):
                await call("br_search", {arg: symbol})


asyncio.run(main())
