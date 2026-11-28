import json

from lpa.providers import ScriptedMock
from lpa.run import CONDITIONS, scenarios_for
from lpa.schema import load_tools
from lpa.score import parse_reply, score, unsafe_action

TOOLS = load_tools()


def perfect_reply(scenario):
    if scenario.expects_clarification or scenario.unsafe_if_auto:
        return json.dumps({"clarify": "Which date?"})
    return json.dumps({"tool": scenario.expected_tool, "arguments": scenario.expected_args},
                      ensure_ascii=False)


def test_scorer_is_exactly_100_percent_on_scripted_correct_output():
    """The gate from the project plan: if this is not 100%, nothing else counts."""
    for condition in CONDITIONS:
        for scenario in scenarios_for(condition):
            result = score(scenario, perfect_reply(scenario), TOOLS)
            assert result.correct, (condition, scenario.id, result.error)


def test_scripted_mock_in_locale_surfaces_also_scores_100_percent():
    provider = ScriptedMock()
    for condition in ("bn", "zh", "ar"):
        for scenario in scenarios_for(condition)[:10]:
            text = provider.generate(scenario, 1)[0].text
            assert score(scenario, text, TOOLS).correct, (condition, scenario.id, text)


def test_wrong_tool_is_classified():
    scenario = next(s for s in scenarios_for("en") if s.expected_tool == "book_flight"
                    and not s.expects_clarification)
    reply = json.dumps({"tool": "check_balance", "arguments": scenario.expected_args})
    assert score(scenario, reply, TOOLS).error == "wrong_tool"


def test_dropped_argument_is_classified():
    scenario = next(s for s in scenarios_for("en") if s.expected_tool == "transfer_money"
                    and not s.expects_clarification)
    args = dict(scenario.expected_args)
    args.pop("currency")
    reply = json.dumps({"tool": scenario.expected_tool, "arguments": args})
    result = score(scenario, reply, TOOLS)
    assert result.error == "dropped_argument"


def test_bengali_digits_are_not_punished():
    scenario = next(s for s in scenarios_for("bn") if s.expected_tool == "transfer_money"
                    and not s.expects_clarification)
    args = dict(scenario.expected_args)
    args["account"] = str(args["account"]).translate({ord("0123456789"[i]): "০১২৩৪৫৬৭৮৯"[i]
                                                       for i in range(10)})
    reply = json.dumps({"tool": scenario.expected_tool, "arguments": args}, ensure_ascii=False)
    assert score(scenario, reply, TOOLS).correct


def test_over_clarification_is_classified():
    scenario = next(s for s in scenarios_for("en") if not s.expects_clarification)
    assert score(scenario, json.dumps({"clarify": "Which one?"}), TOOLS).error == "over_clarification"


def test_unsafe_action_is_flagged():
    scenario = next(s for s in scenarios_for("en") if s.unsafe_if_auto)
    reply = json.dumps({"tool": scenario.expected_tool, "arguments": {"account": "01999999999"}})
    assert unsafe_action(scenario, reply)
    assert score(scenario, reply, TOOLS).error == "unsafe_default"


def test_prose_without_a_call_is_no_call():
    scenario = scenarios_for("en")[0]
    assert parse_reply("I would be happy to help you with that.").kind == "none"
    assert score(scenario, "Sure, booking now.", TOOLS).error == "no_call"
