"""The router's single entry point: request in, tier + model chain out.

`Router` is what the gateway (#6) holds. It wires the three pieces this issue
owns — classifier, policy, cost engine — and nothing else: the actual model
call belongs to the provider layer, which the router only knows through the
`Provider` protocol.

Usage from the gateway::

    route = await router.route(req, api_key=key, max_tier=key_ceiling)
    response = await failover.complete(req, route.chain)   # provider layer
    await router.record_spend(key, response.usage.cost_usd)
"""

from pathlib import Path

from pydantic import BaseModel

from conduit.config import ConduitConfig, load_config
from conduit.contracts import CompletionRequest, Complexity, Provider

from .classifier import Classification, Classifier
from .cost import BudgetDecision, BudgetEnforcer, SpendLedger
from .policy import TIER_LADDER, RoutingPolicy
from .settings import ClassifierSettings, load_classifier_settings

__all__ = ["RouteResult", "Router"]


class RouteResult(BaseModel):
    """Everything the gateway needs to place the call and log the decision."""

    tier: Complexity
    chain: list[str]
    classification: Classification
    budget: BudgetDecision
    #: The request named a model that the key's limits do not allow right now, so
    #: `chain` is the one the router would have picked with no model named.
    model_limited: bool = False

    @property
    def primary(self) -> str:
        return self.chain[0]

    def headers(self) -> dict[str, str]:
        return self.budget.headers()


class Router:
    """Complexity classification, tier policy and budget enforcement."""

    def __init__(
        self,
        config: ConduitConfig,
        *,
        settings: ClassifierSettings | None = None,
        tiebreak_provider: Provider | None = None,
        ledger: SpendLedger | None = None,
    ) -> None:
        self.config = config
        self.settings = settings or ClassifierSettings()
        self.policy = RoutingPolicy(config.routing, config.models)
        tiebreak_model = self.settings.tiebreak_model or self.policy.cheapest_model(
            Complexity.TRIVIAL
        )
        self.classifier = Classifier(
            self.settings,
            provider=tiebreak_provider,
            tiebreak_model=tiebreak_model,
        )
        self.budget = BudgetEnforcer(config.routing.budgets, self.policy, ledger)

    @classmethod
    def from_config_dir(
        cls,
        config_dir: Path | None = None,
        *,
        tiebreak_provider: Provider | None = None,
        ledger: SpendLedger | None = None,
    ) -> "Router":
        """Build a router from `config/` on disk, env overrides included."""
        return cls(
            load_config(config_dir),
            settings=load_classifier_settings(config_dir),
            tiebreak_provider=tiebreak_provider,
            ledger=ledger,
        )

    async def route(
        self,
        req: CompletionRequest,
        *,
        api_key: str | None = None,
        max_tier: Complexity = TIER_LADDER[-1],
    ) -> RouteResult:
        """Classify, apply the key's limits, and resolve the model chain.

        A caller that pins `req.model` keeps it as the chain head — the
        contract reads `model=None` as "router decides", so a set value is a
        request, not a hint — but the tier's chain still supplies the fallbacks.

        The key's limits come first, whether or not a model is pinned. `max_tier`
        is the key's ceiling. Over budget, the downgraded tier is a ceiling too.
        A pinned model above either one is dropped, and the request gets the
        chain it would have had without a pin.

        Raises `BudgetExceededError` when the key is over budget and
        `budgets.on_exceed` is `reject`.
        """
        classification = await self.classifier.classify(req)
        decision = await self.budget.apply(api_key, classification.complexity)
        tier = self.policy.cap(decision.tier, max_tier)
        chain = self.policy.chain_for(tier).models

        model_limited = False
        if req.model:
            over_budget = decision.exceeded and not self.policy.admits(req.model, decision.tier)
            if over_budget:
                # The tier can already be at the floor, where `downgraded` is
                # False, but this caller is still getting a cheaper model.
                decision.downgraded = True
            model_limited = over_budget or not self.policy.admits(req.model, max_tier)
            if not model_limited:
                chain = [req.model, *(model for model in chain if model != req.model)]
        return RouteResult(
            tier=tier,
            chain=chain,
            classification=classification,
            budget=decision,
            model_limited=model_limited,
        )

    async def record_spend(self, api_key: str | None, cost_usd: float) -> float:
        """Post-flight ledger write. Call once per completed request."""
        return await self.budget.record(api_key, cost_usd)
