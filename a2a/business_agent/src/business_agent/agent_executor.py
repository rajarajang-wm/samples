# Copyright 2026 UCP Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""UCP."""

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable
from typing import Any
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.types import AgentExtension, DataPart, Part, TextPart
from a2a.utils import (
    get_data_parts,
    new_agent_parts_message,
    new_agent_text_message,
)
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    SystemMessage,
    TextBlock,
    create_sdk_mcp_server,
    query as claude_query,
    tool,
)
from claude_agent_sdk.types import (
    PermissionResultAllow,
    PermissionResultDeny,
    ToolPermissionContext,
)
from ucp_sdk.models.schemas.shopping.types.payment_instrument import (
    PaymentInstrument,
)
from ucp_sdk.models.schemas.ucp import ResponseCheckout as UcpMetadata
from .agent import (
    AGENT_INSTRUCTION,
    AGENT_MODEL,
    SHOPPING_TOOLS,
    ToolContext,
    record_tool_result,
)
from .constants import (
    A2A_UCP_EXTENSION_URL,
    AGENT_EXTENSIONS_STATE_KEY,
    AGENT_LATEST_TOOL_RESULT,
    AGENT_PAYMENT_STATE,
    AGENT_UCP_METADATA_STATE,
    UCP_AGENT_HEADER,
    UCP_PAYMENT_DATA_KEY,
    UCP_RISK_SIGNALS_KEY,
)
from .ucp_profile_resolver import ProfileResolver


class UcpRequestProcessor:
    """Handle UCP-specific request processing."""

    def __init__(self, profile_resolver: ProfileResolver):
        """Initialize the UCP request processor.

        Args:
            profile_resolver: The profile resolver instance.

        """
        self.profile_resolver = profile_resolver

    def prepare_ucp_metadata(self, context: RequestContext) -> UcpMetadata:
        """Prepare UCP metadata from the request context.

        Args:
            context: The request context.

        Returns:
            UcpMetadata: The prepared UCP metadata.

        Raises:
            ValueError: If required headers or profiles are missing.

        """
        if A2A_UCP_EXTENSION_URL not in context.requested_extensions:
            raise ValueError("UCP Extension is required for this agent")

        headers = context.call_context.state.get("headers")  # type: ignore

        ucp_agent_header_key = next(
            (key for key in headers if key.lower() == UCP_AGENT_HEADER.lower()),
            None,
        )

        if not ucp_agent_header_key:
            raise ValueError("UCP-Agent should be present in request headers")

        ucp_agent_header_value = headers[ucp_agent_header_key]

        match = re.search(r'profile="([^"]*)"', ucp_agent_header_value)
        if not match or not match.group(1):
            raise ValueError(
                "Client profile URL is missing or empty in UCP-Agent header"
            )

        client_profile_url = match.group(1)
        client_profile_metadata = self.profile_resolver.resolve_profile(
            client_profile_url
        )
        return self.profile_resolver.get_ucp_metadata(client_profile_metadata)


class ClaudeAgentExecutor(AgentExecutor):
    """Claude Agent SDK executor implementation."""

    def __init__(self, extensions: list[AgentExtension]):
        """Initialize the Claude agent executor.

        Args:
            extensions: List of agent extensions to be used.

        """
        self.extensions = extensions or []
        self.profile_resolver = ProfileResolver()
        self.ucp_processor = UcpRequestProcessor(self.profile_resolver)
        self.session_states: dict[str, dict[str, Any]] = {}
        self.claude_sessions: dict[str, str] = {}

    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Cancel the execution of a specific task.

        Args:
            context: The request context.
            event_queue: The event queue.

        """
        raise NotImplementedError(
            "Cancellation is not implemented for ClaudeAgentExecutor."
        )

    def _get_session_state(self, context: RequestContext) -> dict[str, Any]:
        """Get the state for the current A2A context.

        Args:
            context: The request context.

        Returns:
            dict[str, Any]: Mutable state for this conversation.

        """
        return self.session_states.setdefault(str(context.context_id), {})

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Execute the agent for the given context.

        Args:
            context: The request context.
            event_queue: The event queue.

        """
        if not context.message:
            raise ValueError("Message should be present in request context")

        self._activate_extensions(context)
        ucp_metadata = self.ucp_processor.prepare_ucp_metadata(context)

        query, payment_data = self._prepare_input(context)

        try:
            result_parts = await self._run_agent_and_process_response(
                query, context, ucp_metadata, payment_data
            )
            await event_queue.enqueue_event(
                new_agent_parts_message(result_parts, context.context_id, None)
            )

        except Exception as e:
            await event_queue.enqueue_event(
                new_agent_text_message(
                    f"Error: {context.context_id} - {str(e)}",
                )
            )

    def _activate_extensions(self, context: RequestContext):
        """Activate extensions based on the request context.

        Args:
            context: The request context.

        """
        if context.requested_extensions:
            for ext in self.extensions:
                if ext.uri in context.requested_extensions:
                    context.add_activated_extension(ext.uri)

    def _prepare_input(
        self,
        context: RequestContext,
    ) -> tuple[str, dict | None]:
        """Prepare user query and payment mandate from the request context.

        Args:
            context: The request context.

        Returns:
            tuple[str, dict | None]: The query and payment data.

        """
        query = context.get_user_input()
        data_list = get_data_parts(context.message.parts)  # type: ignore
        payment_payload: dict[str, Any] = {}
        payment_keys = [UCP_PAYMENT_DATA_KEY, UCP_RISK_SIGNALS_KEY]

        # extract payment data related structured inputs
        # for processing by tools from the state
        for data_part in data_list:
            for key in payment_keys:
                if key in data_part:
                    value = data_part.pop(key)
                    if key == UCP_PAYMENT_DATA_KEY:
                        payment_payload[key] = PaymentInstrument.model_validate(value)
                    else:
                        payment_payload[key] = value

            if data_part:
                query += "\n" + json.dumps(data_part)

        return query, payment_payload or None

    def _build_initial_state_delta(
        self,
        context: RequestContext,
        ucp_metadata: UcpMetadata,
        payment_data: dict | None,
    ) -> dict:
        """Build the initial state delta for the agent run.

        Args:
            context: The request context.
            ucp_metadata: The UCP metadata.
            payment_data: The payment data.

        Returns:
            dict: The initial state delta.

        """
        state = self._get_session_state(context)
        state.update(
            {
                AGENT_UCP_METADATA_STATE: ucp_metadata,
                AGENT_EXTENSIONS_STATE_KEY: context.requested_extensions,
                AGENT_PAYMENT_STATE: payment_data,
                AGENT_LATEST_TOOL_RESULT: None,
            }
        )
        return state

    def _build_tool_server(self, tool_context: ToolContext):
        """Create an in-process MCP server for shopping tools."""

        async def invoke_tool(
            func: Callable,
            args: dict[str, Any],
        ) -> dict[str, Any]:
            try:
                response = func(tool_context, **args)
                if asyncio.iscoroutine(response):
                    response = await response
                record_tool_result(tool_context, response)
                return {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(response, default=str),
                        }
                    ]
                }
            except Exception as e:
                return {
                    "content": [
                        {
                            "type": "text",
                            "text": f"Error running {func.__name__}: {str(e)}",
                        }
                    ],
                    "is_error": True,
                }

        tool_definitions = []

        @tool(
            "search_shopping_catalog",
            "Search the product catalog for products that match a query.",
            {"query": str},
        )
        async def search_tool(args: dict[str, Any]) -> dict[str, Any]:
            return await invoke_tool(SHOPPING_TOOLS[0], args)

        tool_definitions.append(search_tool)

        @tool(
            "add_to_checkout",
            "Add a product to the checkout session.",
            {
                "type": "object",
                "properties": {
                    "product_id": {"type": "string"},
                    "quantity": {"type": "integer", "default": 1},
                },
                "required": ["product_id"],
            },
        )
        async def add_tool(args: dict[str, Any]) -> dict[str, Any]:
            return await invoke_tool(SHOPPING_TOOLS[1], args)

        tool_definitions.append(add_tool)

        @tool(
            "remove_from_checkout",
            "Remove a product from the checkout session.",
            {"product_id": str},
        )
        async def remove_tool(args: dict[str, Any]) -> dict[str, Any]:
            return await invoke_tool(SHOPPING_TOOLS[2], args)

        tool_definitions.append(remove_tool)

        @tool(
            "update_checkout",
            "Update the quantity of a product in the checkout session.",
            {"product_id": str, "quantity": int},
        )
        async def update_tool(args: dict[str, Any]) -> dict[str, Any]:
            return await invoke_tool(SHOPPING_TOOLS[3], args)

        tool_definitions.append(update_tool)

        @tool("get_checkout", "Retrieve the current checkout session.", {})
        async def get_tool(args: dict[str, Any]) -> dict[str, Any]:
            return await invoke_tool(SHOPPING_TOOLS[4], args)

        tool_definitions.append(get_tool)

        @tool(
            "start_payment",
            "Ask for required information to proceed with payment.",
            {},
        )
        async def payment_tool(args: dict[str, Any]) -> dict[str, Any]:
            return await invoke_tool(SHOPPING_TOOLS[5], args)

        tool_definitions.append(payment_tool)

        @tool(
            "update_customer_details",
            "Add delivery address and optional email to the checkout.",
            {
                "type": "object",
                "properties": {
                    "first_name": {"type": "string"},
                    "last_name": {"type": "string"},
                    "street_address": {"type": "string"},
                    "address_locality": {"type": "string"},
                    "address_region": {"type": "string"},
                    "postal_code": {"type": "string"},
                    "address_country": {"type": ["string", "null"], "default": "US"},
                    "extended_address": {"type": ["string", "null"]},
                    "email": {"type": ["string", "null"]},
                },
                "required": [
                    "first_name",
                    "last_name",
                    "street_address",
                    "address_locality",
                    "address_region",
                    "postal_code",
                ],
            },
        )
        async def customer_tool(args: dict[str, Any]) -> dict[str, Any]:
            return await invoke_tool(SHOPPING_TOOLS[6], args)

        tool_definitions.append(customer_tool)

        @tool(
            "complete_checkout",
            "Complete checkout after payment data has been provided.",
            {},
        )
        async def complete_tool(args: dict[str, Any]) -> dict[str, Any]:
            return await invoke_tool(SHOPPING_TOOLS[7], args)

        tool_definitions.append(complete_tool)

        return create_sdk_mcp_server(
            name="ucp_shopping",
            version="1.0.0",
            tools=tool_definitions,
        )

    async def _run_agent_and_process_response(
        self,
        query: str,
        context: RequestContext,
        ucp_metadata: UcpMetadata,
        payment_data: dict | None,
    ) -> list[Part]:
        """Run the Claude agent and process the response.

        Args:
            query: The user query.
            context: The request context.
            ucp_metadata: The UCP metadata.
            payment_data: The payment data.

        Returns:
            list[Part]: The response parts.

        """
        state = self._build_initial_state_delta(
            context, ucp_metadata, payment_data
        )
        tool_context = ToolContext(state)
        tool_server = self._build_tool_server(tool_context)
        allowed_tools = [
            f"mcp__ucp_shopping__{tool_func.__name__}"
            for tool_func in SHOPPING_TOOLS
        ]

        async def can_use_tool(
            tool_name: str,
            input_data: dict,
            tool_context: ToolPermissionContext,
        ) -> PermissionResultAllow | PermissionResultDeny:
            if tool_name in allowed_tools:
                return PermissionResultAllow()
            return PermissionResultDeny(
                message="Only UCP shopping MCP tools are available."
            )

        context_id = str(context.context_id)
        options = ClaudeAgentOptions(
            system_prompt=AGENT_INSTRUCTION,
            model=AGENT_MODEL,
            mcp_servers={"ucp_shopping": tool_server},
            allowed_tools=allowed_tools,
            can_use_tool=can_use_tool,
            setting_sources=[],
            resume=self.claude_sessions.get(context_id),
            max_turns=12,
        )

        response_text = ""
        async for message in claude_query(
            prompt=self._build_prompt_stream(query),
            options=options,
        ):
            if isinstance(message, SystemMessage) and message.subtype == "init":
                self.claude_sessions[context_id] = message.data["session_id"]
            elif isinstance(message, AssistantMessage):
                response_text += self._extract_text(message)
            elif isinstance(message, ResultMessage):
                response_text = self._process_result_message(
                    message,
                    response_text,
                )

        latest_result = state.get(AGENT_LATEST_TOOL_RESULT)
        if latest_result:
            return [Part(root=DataPart(data=latest_result))]
        if response_text:
            return [Part(root=TextPart(text=response_text))]
        return [Part(root=TextPart(text="I could not complete the request."))]

    def _extract_text(self, message: AssistantMessage) -> str:
        """Extract text blocks from a Claude assistant message."""
        return "".join(
            block.text
            for block in message.content
            if isinstance(block, TextBlock) and block.text
        )

    def _process_result_message(
        self,
        message: ResultMessage,
        response_text: str,
    ) -> str:
        """Return final text or raise a clear error for Claude result messages."""
        if message.is_error:
            raise RuntimeError(self._format_result_error(message))

        return message.result or response_text

    def _format_result_error(self, message: ResultMessage) -> str:
        """Format safe diagnostics from a Claude error result."""
        details = [
            f"subtype={message.subtype}",
            f"stop_reason={message.stop_reason or 'unknown'}",
        ]

        if message.api_error_status is not None:
            details.append(f"api_error_status={message.api_error_status}")
        if message.errors:
            details.append(f"errors={'; '.join(message.errors)}")
        if message.result and message.result != message.subtype:
            details.append(f"result={message.result}")

        return "Claude Code returned an error result: " + ", ".join(details)

    async def _build_prompt_stream(self, prompt: str) -> AsyncIterator[dict[str, Any]]:
        """Yield the user prompt in Claude Agent SDK streaming input format."""
        yield {
            "type": "user",
            "message": {"role": "user", "content": prompt},
            "parent_tool_use_id": None,
            "session_id": "default",
        }
