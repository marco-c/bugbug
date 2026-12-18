"""The tools, against a mocked hackbot-api."""

import pytest
from conftest import USER
from fastmcp.exceptions import ToolError

TOOL_CALLS = {
    "list_agents": {},
}


@pytest.mark.parametrize("tool", sorted(TOOL_CALLS))
async def test_every_call_is_on_behalf_of_the_authenticated_user(
    tool, api, signed_in, mcp_client
):
    signed_in(email="Dev@Mozilla.com")

    await mcp_client.call_tool(tool, TOOL_CALLS[tool])

    assert api.requests
    for request in api.requests:
        assert request.headers["X-On-Behalf-Of"] == USER
        assert request.headers["X-API-Key"] == "test-key"


async def test_tools_refuse_a_token_without_a_google_account_id(
    api, signed_in, mcp_client
):
    signed_in(sub=None)

    with pytest.raises(ToolError, match="mozilla.com"):
        await mcp_client.call_tool("list_agents", {})
    assert api.requests == []


async def test_no_tool_takes_an_identity_argument(server):
    for tool in await server.list_tools():
        params = set(tool.parameters.get("properties", {}))
        assert not params & {"email", "user", "on_behalf_of", "requested_by"}, tool.name


@pytest.mark.parametrize("tool", sorted(TOOL_CALLS))
async def test_tools_refuse_a_caller_without_a_mozilla_identity(
    tool, api, signed_in, mcp_client
):
    signed_in(google_user_data={"hd": "example.com"})

    with pytest.raises(ToolError, match="mozilla.com"):
        await mcp_client.call_tool(tool, TOOL_CALLS[tool])
    assert api.requests == []
