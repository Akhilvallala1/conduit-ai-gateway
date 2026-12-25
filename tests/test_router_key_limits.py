"""A key's tier ceiling and daily budget apply to every request.

A request can name its own model. These tests cover both halves of that: a model
within the key's limits is the one that answers, and a model above them is not.
Above the ceiling is an error. Over budget, `budgets.on_exceed` decides.
"""

from typing import Literal

import pytest

from conduit.config import ConduitConfig, GuardsConfig, ModelsConfig, ModelSpec, RoutingConfig
from conduit.contracts import CompletionRequest, Complexity
from conduit.router import (
    BUDGET_EXCEEDED_HEADER,
    BudgetExceededError,
    ModelNotAllowedError,
    Router,
    RoutingPolicy,
    SpendLedger,
)

KEY = "k1"
LIMIT_USD = 1.0

TRIVIAL_PROMPT = "Extract the company name from: Acme Corp, 200 seats."
COMPLEX_PROMPT = (
    "Analyze this discount request against the policy hierarchy and explain "
    "which clause drove the decision. Request: 26% off list on a two-year term."
)


def spec(price: float, *tiers: Complexity) -> ModelSpec:
    return ModelSpec(
        provider="fake",
        input_per_1m_usd=price,
        output_per_1m_usd=price * 5,
        context_window=100_000,
        tiers=list(tiers),
    )


# The same overlap as `config/models.yaml`: a model can serve more than one tier.
MODELS = ModelsConfig(
    models={
        "cheap": spec(1.0, Complexity.TRIVIAL, Complexity.STANDARD),
        "mid": spec(2.0, Complexity.STANDARD, Complexity.COMPLEX),
        "dear": spec(5.0, Complexity.COMPLEX),
    }
)

ROUTING = {
    "trivial": ["cheap"],
    "standard": ["mid", "cheap"],
    "complex": ["dear", "mid"],
}


OnExceed = Literal["downgrade_tier", "reject"]


def routing_config(on_exceed: OnExceed = "downgrade_tier") -> RoutingConfig:
    return RoutingConfig.model_validate(
        {
            "tiers": ROUTING,
            "budgets": {"default_daily_usd": LIMIT_USD, "on_exceed": on_exceed},
        }
    )


async def build_router(*, spent: float = 0.0, on_exceed: OnExceed = "downgrade_tier") -> Router:
    config = ConduitConfig(
        routing=routing_config(on_exceed),
        models=MODELS,
        guards=GuardsConfig(),
    )
    ledger = SpendLedger()
    await ledger.record(KEY, spent)
    return Router(config, ledger=ledger)


def request(prompt: str, model: str | None = None) -> CompletionRequest:
    return CompletionRequest.model_validate(
        {"messages": [{"role": "user", "content": prompt}], "model": model}
    )


async def test_the_prompts_land_on_the_tiers_these_tests_assume() -> None:
    router = await build_router()
    assert (await router.route(request(TRIVIAL_PROMPT))).tier is Complexity.TRIVIAL
    assert (await router.route(request(COMPLEX_PROMPT))).tier is Complexity.COMPLEX


# -- Within the limits: the caller gets the model it named ------------------- #


@pytest.mark.parametrize("prompt", [TRIVIAL_PROMPT, COMPLEX_PROMPT])
@pytest.mark.parametrize("model", ["cheap", "mid", "dear"])
async def test_a_key_within_its_limits_gets_the_model_it_named(prompt: str, model: str) -> None:
    router = await build_router()
    route = await router.route(request(prompt, model), api_key=KEY)
    assert route.primary == model
    assert not route.model_replaced
    assert route.headers() == {}


async def test_a_caller_without_a_key_has_no_budget_to_apply() -> None:
    router = await build_router()
    route = await router.route(request(TRIVIAL_PROMPT, "dear"), api_key=None)
    assert route.primary == "dear"


# -- Daily budget ------------------------------------------------------------ #


@pytest.mark.parametrize("prompt", [TRIVIAL_PROMPT, COMPLEX_PROMPT])
async def test_over_budget_a_model_above_the_downgraded_tier_is_replaced(prompt: str) -> None:
    router = await build_router(spent=2.0)
    unnamed = await router.route(request(prompt), api_key=KEY)
    named = await router.route(request(prompt, "dear"), api_key=KEY)

    assert named.chain == unnamed.chain
    assert named.tier is unnamed.tier
    assert "dear" not in named.chain
    assert named.model_replaced
    assert "action=downgrade_tier" in named.headers()[BUDGET_EXCEEDED_HEADER]


async def test_over_budget_a_model_within_the_downgraded_tier_is_kept() -> None:
    router = await build_router(spent=2.0)
    # complex -> standard, and "cheap" is no dearer than standard allows.
    route = await router.route(request(COMPLEX_PROMPT, "cheap"), api_key=KEY)
    assert route.tier is Complexity.STANDARD
    assert route.chain == ["cheap", "mid"]
    assert not route.model_replaced


async def test_reject_refuses_an_over_budget_key_whatever_model_it_names() -> None:
    router = await build_router(spent=2.0, on_exceed="reject")
    for model in (None, "cheap", "dear"):
        with pytest.raises(BudgetExceededError):
            await router.route(request(TRIVIAL_PROMPT, model), api_key=KEY)


# -- Tier ceiling ------------------------------------------------------------ #


@pytest.mark.parametrize("prompt", [TRIVIAL_PROMPT, COMPLEX_PROMPT])
@pytest.mark.parametrize("spent", [0.0, 2.0])
@pytest.mark.parametrize(
    ("max_tier", "model", "model_tier"),
    [
        (Complexity.TRIVIAL, "mid", Complexity.STANDARD),
        (Complexity.TRIVIAL, "dear", Complexity.COMPLEX),
        (Complexity.STANDARD, "dear", Complexity.COMPLEX),
    ],
)
async def test_a_model_above_the_keys_ceiling_is_an_error(
    prompt: str, spent: float, max_tier: Complexity, model: str, model_tier: Complexity
) -> None:
    router = await build_router(spent=spent)
    with pytest.raises(ModelNotAllowedError) as caught:
        await router.route(request(prompt, model), api_key=KEY, max_tier=max_tier)
    assert (caught.value.model, caught.value.model_tier, caught.value.max_tier) == (
        model,
        model_tier,
        max_tier,
    )


async def test_the_ceiling_is_checked_before_the_budget() -> None:
    """A 429 invites a retry tomorrow, and this request would fail then too."""
    router = await build_router(spent=2.0, on_exceed="reject")
    with pytest.raises(ModelNotAllowedError):
        await router.route(
            request(TRIVIAL_PROMPT, "dear"), api_key=KEY, max_tier=Complexity.TRIVIAL
        )


@pytest.mark.parametrize("spent", [0.0, 2.0])
async def test_a_model_the_gateway_does_not_have_goes_to_the_routers_pick(spent: float) -> None:
    router = await build_router(spent=spent)
    limits = {"api_key": KEY, "max_tier": Complexity.TRIVIAL}
    unnamed = await router.route(request(TRIVIAL_PROMPT), **limits)
    named = await router.route(request(TRIVIAL_PROMPT, "not-in-the-registry"), **limits)
    assert named == unnamed


@pytest.mark.parametrize("prompt", [TRIVIAL_PROMPT, COMPLEX_PROMPT])
@pytest.mark.parametrize(
    ("max_tier", "model"),
    [
        (Complexity.TRIVIAL, "cheap"),
        (Complexity.STANDARD, "cheap"),
        (Complexity.STANDARD, "mid"),
    ],
)
async def test_a_model_at_or_below_the_keys_ceiling_is_kept(
    prompt: str, max_tier: Complexity, model: str
) -> None:
    router = await build_router()
    route = await router.route(request(prompt, model), api_key=KEY, max_tier=max_tier)
    assert route.primary == model
    assert not route.model_replaced


@pytest.mark.parametrize("max_tier", list(Complexity))
@pytest.mark.parametrize("spent", [0.0, 2.0])
@pytest.mark.parametrize("prompt", [TRIVIAL_PROMPT, COMPLEX_PROMPT])
@pytest.mark.parametrize("model", [None, "", "cheap", "mid", "dear"])
async def test_no_hop_in_the_chain_is_above_the_keys_ceiling(
    max_tier: Complexity, spent: float, prompt: str, model: str | None
) -> None:
    """The fallbacks count too: a failed first hop must not lead to a dearer one."""
    router = await build_router(spent=spent)
    try:
        route = await router.route(request(prompt, model), api_key=KEY, max_tier=max_tier)
    except ModelNotAllowedError:
        assert model
        assert not router.policy.admits(model, max_tier)
        return
    assert route.chain
    assert all(router.policy.admits(hop, max_tier) for hop in route.chain)


# -- The rule itself --------------------------------------------------------- #


def test_admits_goes_by_the_lowest_tier_a_model_serves() -> None:
    policy = RoutingPolicy(routing_config(), MODELS)
    allowed = {
        tier: [model for model in MODELS.models if policy.admits(model, tier)]
        for tier in Complexity
    }
    assert allowed == {
        Complexity.TRIVIAL: ["cheap"],
        Complexity.STANDARD: ["cheap", "mid"],
        Complexity.COMPLEX: ["cheap", "mid", "dear"],
    }


def test_admits_treats_a_model_it_cannot_place_as_the_top_tier() -> None:
    routing = routing_config()
    for policy in (RoutingPolicy(routing, MODELS), RoutingPolicy(routing)):
        assert not policy.admits("not-in-the-registry", Complexity.STANDARD)
        assert policy.admits("not-in-the-registry", Complexity.COMPLEX)
        assert policy.lowest_tier("not-in-the-registry") is None


def test_a_model_with_no_tiers_listed_counts_as_the_top_tier() -> None:
    policy = RoutingPolicy(routing_config(), MODELS)
    policy.models = ModelsConfig(models={"unlisted": spec(1.0)})
    assert policy.lowest_tier("unlisted") is Complexity.COMPLEX
