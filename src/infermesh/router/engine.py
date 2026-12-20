"""Turns a requested model name into an ordered list of candidates."""

from collections.abc import Callable

from infermesh.config import RoutingConfig
from infermesh.errors import ApiError
from infermesh.providers.registry import ProviderRegistry
from infermesh.router.base import Candidate, Decision, Policy, RouteRequest
from infermesh.router.learned import DEFAULT_WEIGHTS, LearnedPolicy, Model
from infermesh.router.policies import BestPolicy, CheapestPolicy, FixedPolicy, RulesPolicy

VIRTUAL_MODELS = ("auto", "auto-cheap", "auto-best", "auto-private")


def _always_healthy(provider: str) -> bool:
    return True


class Router:
    def __init__(
        self,
        registry: ProviderRegistry,
        config: RoutingConfig,
        is_healthy: Callable[[str], bool] = _always_healthy,  # real health state: Step 2.6
    ) -> None:
        self._registry = registry
        self._is_healthy = is_healthy
        cheapest = CheapestPolicy()
        self._policies: dict[str, Policy] = {
            "auto": self._default_policy(config),
            "auto-cheap": cheapest,
            "auto-best": BestPolicy(),
            "auto-private": cheapest,  # plus the privacy filter
        }

    def _default_policy(self, config: RoutingConfig) -> Policy:
        if config.default_policy == "rules":
            return RulesPolicy()
        if config.default_policy == "learned":
            return LearnedPolicy(Model.load(config.weights or DEFAULT_WEIGHTS))
        if config.default_policy == "cheapest-healthy":
            return CheapestPolicy()
        # Fail at startup, not on the first request.
        if config.fixed_model is None:
            raise ValueError("routing.default_policy is 'fixed' but routing.fixed_model is not set")
        try:
            _, model = self._registry.resolve(config.fixed_model)
        except ApiError as exc:
            raise ValueError(f"routing.fixed_model '{config.fixed_model}' does not exist") from exc
        if not model.auto_route:
            raise ValueError(f"routing.fixed_model '{config.fixed_model}' has auto_route: false")
        return FixedPolicy(model.qualified_id)

    def route(self, req: RouteRequest) -> Decision:
        policy = self._policies.get(req.requested_model)
        if policy is None:
            return self._explicit(req)
        private = req.private or req.requested_model == "auto-private"
        ranked, reason = policy.rank(req, self._eligible(req, private))
        if not ranked:
            # Only `fixed` can drop candidates: its one model was filtered out above.
            raise ApiError(
                503, f"no usable model ({reason})", type_="api_error", code="no_candidate"
            )
        return Decision(ranked, policy.name, reason)

    def _explicit(self, req: RouteRequest) -> Decision:
        """The client named a model: honour it exactly, but never break a privacy demand."""
        provider, model = self._registry.resolve(req.requested_model)
        if req.allowed_models is not None and model.qualified_id not in req.allowed_models:
            raise ApiError(
                403,
                f"this API key may not use '{req.requested_model}'",
                type_="permission_error",
                code="model_not_allowed",
                param="model",
            )
        if req.private and not model.private:
            raise ApiError(
                400,
                f"'{req.requested_model}' is not private, but the request is marked private",
                code="privacy_violation",
                param="model",
            )
        return Decision([Candidate(provider, model)], "explicit", "model named by client")

    def _eligible(self, req: RouteRequest, private: bool) -> list[Candidate]:
        """Apply hard constraints in order; the first one to empty the list names the error."""
        found = [Candidate(p, m) for p, m in self._registry.entries() if m.auto_route]
        if not found:
            raise ApiError(
                503,
                "no models are enabled for auto routing",
                type_="api_error",
                code="no_candidate",
            )
        if req.allowed_models is not None:
            found = [c for c in found if c.model.qualified_id in req.allowed_models]
            if not found:
                raise ApiError(
                    403,
                    "this API key may not use any model that is enabled for auto routing",
                    type_="permission_error",
                    code="model_not_allowed",
                    param="model",
                )
        if private:
            found = [c for c in found if c.model.private]
            if not found:
                raise ApiError(
                    400,
                    "no private model is enabled for auto routing",
                    code="no_private_model",
                    param="model",
                )
        found = [c for c in found if req.fits(c.model)]
        if not found:
            raise ApiError(
                400,
                f"no eligible model has a context window large enough for this request "
                f"(~{req.prompt_tokens} prompt tokens)",
                code="context_length_exceeded",
                param="messages",
            )
        found = [c for c in found if self._is_healthy(c.provider.name)]
        if not found:
            raise ApiError(
                503, "no healthy provider available", type_="api_error", code="no_healthy_provider"
            )
        return found
