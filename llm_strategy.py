import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import AzureChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr

class ModelStrategy(ABC):
    def __init__(self, model: BaseChatModel, model_name: str) -> None:
        self._model = model
        self.model_name = model_name

    def invoke(
        self,
        messages: Sequence[BaseMessage],
        tools: Sequence[dict[str, Any]] | None = None,
        *,
        max_output_tokens: int | None = None,
        tool_choice: str = "auto",
        temperature: float = 0.0,
    ) -> AIMessage:
        model = self._model.bind_tools(list(tools), tool_choice = tool_choice) if tools else self._model
        options = self._token_limit_options(max_output_tokens)
        if options:
            model = model.bind(**options)
        if temperature is not None:
            model = model.bind(temperature=temperature)

        return model.invoke(list(messages))

    @abstractmethod
    def _token_limit_options(self, limit: int | None) -> dict[str, int]:
        """Translate the shared token limit to this provider's parameter."""
        ...        

class AzureOpenAIStrategy(ModelStrategy):
    def __init__(self) -> None:
        model = AzureChatOpenAI(
            azure_endpoint = os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key = SecretStr(os.environ["AZURE_OPENAI_API_KEY"]),
            api_version = os.environ["AZURE_OPENAI_API_VERSION"],
            azure_deployment = os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
            temperature = 0.0,
        )
        super().__init__(model, os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"])

    def _token_limit_options(self, limit):
        return {"max_completion_tokens": limit} if limit is not None else {}

    def __str__(self) -> str:
        return f"AzureOpenAIStrategy: model={self._model}"

class GoogleGeminiStrategy(ModelStrategy):
    def __init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY.")

        model = ChatGoogleGenerativeAI(
            model = os.environ["GOOGLE_DEPLOYMENT_NAME"],
            google_api_key = api_key,
            temperature = 0.0,
        )
        super().__init__(model, os.environ["GOOGLE_DEPLOYMENT_NAME"])
        
    def _token_limit_options(self, limit):
        return {"max_output_tokens": limit} if limit is not None else {}

    def __str__(self) -> str:
        return f"GoogleGeminiStrategy: model={self._model}"
    

def create_model_strategy(providerIn: str = "") -> ModelStrategy:
    provider = providerIn if providerIn else os.getenv("LLM_PROVIDER", "azure").strip().lower()

    if provider == "azure":
        assert os.getenv("AZURE_OPENAI_ENDPOINT"), "Missing AZURE_OPENAI_ENDPOINT in environment."
        assert os.getenv("AZURE_OPENAI_API_KEY"), "Missing AZURE_OPENAI_API_KEY in environment."
        assert os.getenv("AZURE_OPENAI_API_VERSION"), "Missing AZURE_OPENAI_API_VERSION in environment."
        assert os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"), "Missing AZURE_OPENAI_DEPLOYMENT_NAME in environment."
        return AzureOpenAIStrategy()
    if provider == "google":
        # Verify required configuration exists without printing secrets
        assert os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"), "Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment."
        assert os.getenv("GOOGLE_DEPLOYMENT_NAME"), "Missing GOOGLE_DEPLOYMENT_NAME in environment."
        return GoogleGeminiStrategy()

    raise ValueError(
        f"Unsupported LLM_PROVIDER {provider!r}; choose 'azure' or 'google'."
    )